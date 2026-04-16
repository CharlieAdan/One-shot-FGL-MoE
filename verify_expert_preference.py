import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from args import args
from utils.set_seed import set_random_seed
from utils.taskflow import TaskFlow


class ExpertPreferenceVerifier:
    def __init__(self, args, server):
        self.args = args
        self.server = server
        self.clients = server.clients
        self.device = torch.device(
            "cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu"
        )

        self.semantic_names = ["Community", "Boundary", "Heterophily", "Feature"]
        self.num_semantics = 4

        self.results = {
            "init": {},
            "trained": {},
            "meta": {
                "dataset": str(getattr(args, "dataset", "unknown")),
                "num_clients": int(getattr(args, "num_clients", len(self.clients))),
                "num_rounds": int(getattr(args, "num_rounds", 1)),
                "T_L": int(getattr(args, "T_L", 1)),
                "num_shared_experts": int(getattr(args, "num_shared_experts", 0)),
            },
        }

    def _get_train_mask(self, client):
        if hasattr(client, "_get_mask"):
            return client._get_mask(split="train")
        data = client.data
        if hasattr(data, "train_mask") and int(data.train_mask.sum().item()) > 0:
            return data.train_mask
        return torch.ones(len(data.y), dtype=torch.bool, device=data.y.device)

    def _generate_semantic_masks(self, client, cid):
        data = client.data
        y = data.y
        num_nodes = int(y.shape[0])
        node_device = y.device

        community_mask = torch.zeros(num_nodes, dtype=torch.bool, device=node_device)
        boundary_mask = torch.zeros(num_nodes, dtype=torch.bool, device=node_device)
        heterophily_mask = torch.zeros(num_nodes, dtype=torch.bool, device=node_device)
        feature_mask = torch.zeros(num_nodes, dtype=torch.bool, device=node_device)

        if hasattr(data, "edge_index") and data.edge_index.numel() > 0:
            src = data.edge_index[0]
            dst = data.edge_index[1]
            same_label = (y[src] == y[dst]).float()

            degree = torch.zeros(num_nodes, dtype=torch.float32, device=node_device)
            degree.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))

            homophily = torch.zeros(num_nodes, dtype=torch.float32, device=node_device)
            homophily.scatter_add_(0, src, same_label)
            homophily = homophily / degree.clamp_min(1.0)

            community_mask = homophily > 0.7
            heterophily_mask = homophily < 0.3

            valid_degree = degree[degree > 0]
            if valid_degree.numel() > 0:
                deg_q80 = torch.quantile(valid_degree, 0.8)
                boundary_mask = (degree >= deg_q80) & (homophily < 0.5)

        # Deterministic pseudo "feature" nodes for reproducibility.
        rng = torch.Generator(device="cpu")
        rng.manual_seed(42 + int(cid))
        pick = max(1, int(0.1 * num_nodes))
        feature_idx = torch.randperm(num_nodes, generator=rng)[:pick].to(node_device)
        feature_mask[feature_idx] = True

        return {
            "community": community_mask,
            "boundary": boundary_mask,
            "heterophily": heterophily_mask,
            "feature": feature_mask,
        }

    def _compute_expert_preference(self, client, semantic_masks):
        client.model.eval()
        with torch.no_grad():
            emb, _ = client.model(client.data)
            train_mask = self._get_train_mask(client)

            # [N, E, C]
            expert_logits = [expert(emb) for expert in client.shared_experts]
            expert_logits = torch.stack(expert_logits, dim=1)

            # Use max class confidence per expert to avoid positive/negative logit cancellation.
            expert_conf = F.softmax(expert_logits, dim=2).max(dim=2).values

            num_experts = int(expert_conf.shape[1])
            preference = np.zeros((num_experts, self.num_semantics), dtype=np.float32)
            sem_counts = np.zeros((self.num_semantics,), dtype=np.int64)

            for sem_idx, (_, sem_mask) in enumerate(semantic_masks.items()):
                combined = sem_mask & train_mask
                cnt = int(combined.sum().item())
                sem_counts[sem_idx] = cnt
                if cnt <= 0:
                    continue
                mean_conf = expert_conf[combined].mean(dim=0)
                preference[:, sem_idx] = mean_conf.detach().cpu().numpy()

        row_sum = preference.sum(axis=1, keepdims=True)
        preference = preference / np.clip(row_sum, 1e-8, None)
        return preference, sem_counts

    def _collect_preferences(self):
        all_pref = []
        all_acc = []
        per_client = []

        for cid, client in enumerate(tqdm(self.clients, desc="clients", ncols=80)):
            masks = self._generate_semantic_masks(client, cid)
            pref, sem_counts = self._compute_expert_preference(client, masks)
            all_pref.append(pref)

            eval_out = None
            if hasattr(client, "evaluate"):
                eval_out = client.evaluate(split="test")
            acc = None if eval_out is None else float(eval_out.get("acc", 0.0))
            if acc is not None:
                all_acc.append(acc)

            dom = np.argmax(pref, axis=1).tolist()
            per_client.append(
                {
                    "client_id": int(cid),
                    "acc": acc,
                    "semantic_counts": {
                        self.semantic_names[i]: int(sem_counts[i])
                        for i in range(self.num_semantics)
                    },
                    "dominant_semantic_by_expert": {
                        f"expert_{i}": self.semantic_names[int(dom[i])] for i in range(len(dom))
                    },
                    "preference": pref.tolist(),
                }
            )

        mean_pref = np.mean(all_pref, axis=0) if len(all_pref) > 0 else np.zeros((0, 0), dtype=np.float32)
        mean_acc = float(np.mean(all_acc)) if len(all_acc) > 0 else 0.0

        correct = 0
        max_check = min(4, mean_pref.shape[0], self.num_semantics)
        for i in range(max_check):
            if int(np.argmax(mean_pref[i])) == i:
                correct += 1

        return {
            "mean_preference": mean_pref,
            "mean_acc": mean_acc,
            "correct_count": int(correct),
            "check_count": int(max_check),
            "all_preferences": all_pref,
            "all_accs": all_acc,
            "per_client": per_client,
        }

    def _plot_preference(self, preference, stage):
        os.makedirs("preference_plots", exist_ok=True)
        plt.figure(figsize=(10, 6))

        if preference.size == 0:
            plt.title(f"Expert Preference Matrix ({stage}) - no data")
            out_path = os.path.join("preference_plots", f"{stage}_preference.png")
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close()
            return out_path

        im = plt.imshow(preference, cmap="viridis", aspect="auto")
        plt.xticks(range(self.num_semantics), self.semantic_names)
        plt.yticks(range(preference.shape[0]), [f"Expert {i}" for i in range(preference.shape[0])])
        plt.xlabel("Semantic Type")
        plt.ylabel("Expert Index")
        plt.title(f"Expert Preference Matrix ({stage})")
        plt.colorbar(im, label="Preference Score")

        for i in range(preference.shape[0]):
            for j in range(preference.shape[1]):
                val = float(preference[i, j])
                color = "white" if val < 0.5 else "black"
                plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        out_path = os.path.join("preference_plots", f"{stage}_preference.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        return out_path

    def _analyze_preference_acc_relation(self, all_preferences, all_accs):
        os.makedirs("preference_plots", exist_ok=True)

        if len(all_preferences) == 0 or len(all_accs) == 0:
            return {
                "correlation": None,
                "preference_strength_mean": 0.0,
                "plot": None,
            }

        strengths = []
        for pref in all_preferences:
            max_pref = np.max(pref, axis=1)
            strengths.append(float(np.mean(max_pref)))

        corr = None
        if len(strengths) >= 3 and len(all_accs) == len(strengths):
            corr = float(np.corrcoef(strengths, all_accs)[0, 1])

        plt.figure(figsize=(8, 5))
        plt.scatter(strengths, all_accs, alpha=0.8)
        plt.xlabel("Preference Strength")
        plt.ylabel("Test Accuracy")
        plt.title("Preference Strength vs Test Accuracy")
        plt.grid(alpha=0.3)

        if corr is not None and len(strengths) >= 3:
            z = np.polyfit(strengths, all_accs, 1)
            p = np.poly1d(z)
            xs = np.asarray(strengths, dtype=np.float32)
            plt.plot(xs, p(xs), "r--", alpha=0.8)

        out_path = os.path.join("preference_plots", "preference_vs_acc.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()

        return {
            "correlation": corr,
            "preference_strength_mean": float(np.mean(strengths)),
            "plot": out_path,
        }

    def verify_initial_preference(self):
        print("=" * 80)
        print("[1/3] Verify initial expert preference")
        print("=" * 80)
        res = self._collect_preferences()

        mean_pref = res["mean_preference"]
        for i in range(min(3, len(res["per_client"]))):
            row = res["per_client"][i]
            print(f"client {row['client_id']} acc={row['acc']}")
            print(np.asarray(row["preference"]))

        print("-" * 80)
        print("mean preference:")
        print(mean_pref)
        print(f"initial preference correct: {res['correct_count']}/{res['check_count']}")

        pref_plot = self._plot_preference(mean_pref, "init")

        self.results["init"] = {
            "mean_preference": mean_pref.tolist(),
            "correct_count": int(res["correct_count"]),
            "check_count": int(res["check_count"]),
            "mean_acc": float(res["mean_acc"]),
            "plot": pref_plot,
            "per_client": res["per_client"],
        }

        return res

    def verify_trained_preference(self):
        print("\n" + "=" * 80)
        print("[2/3] Verify trained expert preference")
        print("=" * 80)
        res = self._collect_preferences()

        mean_pref = res["mean_preference"]
        for i in range(min(3, len(res["per_client"]))):
            row = res["per_client"][i]
            print(f"client {row['client_id']} acc={row['acc']}")
            print(np.asarray(row["preference"]))

        print("-" * 80)
        print("mean preference:")
        print(mean_pref)
        print(f"trained preference correct: {res['correct_count']}/{res['check_count']}")
        print(f"trained mean acc: {res['mean_acc']:.4f}")

        pref_plot = self._plot_preference(mean_pref, "trained")
        rel = self._analyze_preference_acc_relation(res["all_preferences"], res["all_accs"])

        self.results["trained"] = {
            "mean_preference": mean_pref.tolist(),
            "correct_count": int(res["correct_count"]),
            "check_count": int(res["check_count"]),
            "mean_acc": float(res["mean_acc"]),
            "plot": pref_plot,
            "preference_acc_relation": rel,
            "per_client": res["per_client"],
        }

        return res, rel

    def save_results(self, path="expert_preference_results.json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        print(f"\n[3/3] Results saved to {path}")


def main():
    set_random_seed(int(getattr(args, "seed", 0)))

    print("Building task flow...")
    task = TaskFlow(args)
    server = task.server

    verifier = ExpertPreferenceVerifier(args, server)
    verifier.verify_initial_preference()

    print("\nStart federated training...")
    server.run()

    verifier.verify_trained_preference()
    verifier.save_results("expert_preference_results.json")

    print("\nDone. Generated files:")
    print("- expert_preference_results.json")
    print("- preference_plots/init_preference.png")
    print("- preference_plots/trained_preference.png")
    print("- preference_plots/preference_vs_acc.png")


if __name__ == "__main__":
    main()

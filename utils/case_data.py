import glob
import json
import os

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch_geometric.data import Data

from datasets.dataset_loader import load_dataset
from datasets.partition import dirichlet_partitioner, get_subgraph_by_node
from datasets.processing import split_train_val_test
from datasets.synthetic_graph_generator import generate_synthetic_graph
from datasets.synthetic_node_scorer import generate_synthetic_node_scores


def _normalize_edge_index(edge_index, num_nodes):
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    edge_index = edge_index.long()
    valid = (
        (edge_index[0] >= 0)
        & (edge_index[1] >= 0)
        & (edge_index[0] < num_nodes)
        & (edge_index[1] < num_nodes)
    )
    edge_index = edge_index[:, valid]
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    edge_index = torch.unique(edge_index, dim=1)
    return edge_index


def _edge_index_to_set(edge_index):
    if edge_index.numel() == 0:
        return set()
    return set(
        (int(edge_index[0, i]), int(edge_index[1, i]))
        for i in range(edge_index.shape[1])
    )


def _edge_set_to_index(edge_set, num_nodes):
    if len(edge_set) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    src = []
    dst = []
    for u, v in edge_set:
        if 0 <= u < num_nodes and 0 <= v < num_nodes:
            src.append(u)
            dst.append(v)
    if len(src) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([src, dst], dtype=torch.long)


def _load_case_shard(file_path):
    """
    PyTorch 2.6 changed torch.load default weights_only=True.
    Case shards are serialized Data objects, so we need weights_only=False.
    """
    try:
        return torch.load(file_path, map_location="cpu", weights_only=False)
    except TypeError:
        # Backward compatibility for older torch versions without weights_only arg.
        return torch.load(file_path, map_location="cpu")


def _dump_json_file(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


class CaseDatasetLoader:
    CASE_ALIAS = {
        "casea": [
            "casea",
            "case_a",
            "synthetic_case_a_smoke",
            "synthetic_case_a_learned_smoke",
        ],
        "caseb": [
            "caseb",
            "case_b",
            "synthetic_case_b_smoke",
            "synthetic_case_b_learned_smoke",
        ],
    }

    def __init__(self, args):
        self.args = args
        self.dataset_name = args.dataset.lower()

    def is_case_dataset(self):
        if self.dataset_name.startswith("synthetic_case_"):
            return True
        return self.dataset_name in self.CASE_ALIAS

    def candidate_names(self):
        if self.dataset_name.startswith("synthetic_case_"):
            return [self.dataset_name]
        return self.CASE_ALIAS.get(self.dataset_name, [self.dataset_name])

    def candidate_roots(self):
        roots = [self.args.dataset_dir, os.path.join(self.args.dataset_dir, "raw_data")]
        if getattr(self.args, "case_data_dir", None):
            roots.insert(0, self.args.case_data_dir)
        return roots

    def resolve_case_dir(self):
        for name in self.candidate_names():
            for root in self.candidate_roots():
                path = os.path.join(root, name)
                if os.path.isdir(path):
                    return path
        return None

    def _normalize_data(self, obj):
        if isinstance(obj, Data):
            return obj
        if isinstance(obj, dict):
            for key in ["data", "graph", "pyg_data"]:
                if key in obj and isinstance(obj[key], Data):
                    return obj[key]
            if all(k in obj for k in ["x", "edge_index", "y"]):
                return Data(x=obj["x"], edge_index=obj["edge_index"], y=obj["y"])
        raise RuntimeError("Unsupported client shard format in case dataset.")

    def _ensure_masks(self, data):
        has_train = (
            hasattr(data, "train_mask") and int(data.train_mask.sum().item()) > 0
        )
        has_val = hasattr(data, "val_mask") and int(data.val_mask.sum().item()) > 0
        has_test = hasattr(data, "test_mask") and int(data.test_mask.sum().item()) > 0
        if has_train and has_val and has_test:
            return data
        return split_train_val_test(data, self.args.train_val_test_split)

    def load(self):
        case_dir = self.resolve_case_dir()
        if case_dir is None:
            return None, None

        shard_files = sorted(glob.glob(os.path.join(case_dir, "client_*.pt")))
        if len(shard_files) == 0:
            return None, None

        max_clients = min(self.args.num_clients, len(shard_files))
        clients_data = []
        for file_path in shard_files[:max_clients]:
            shard_obj = _load_case_shard(file_path)
            data = self._normalize_data(shard_obj)
            data.edge_index = _normalize_edge_index(data.edge_index, data.num_nodes)
            data = self._ensure_masks(data)
            clients_data.append(data)

        eval_artifacts = {
            "case_dir": case_dir,
            "oracle_case_a_eval": os.path.join(case_dir, "oracle_case_a_eval.npz"),
            "learned_case_a_eval": os.path.join(case_dir, "learned_case_a_eval.npz"),
            "oracle_case_b_eval": os.path.join(case_dir, "oracle_case_b_eval.npz"),
            "learned_case_b_eval": os.path.join(case_dir, "learned_case_b_eval.npz"),
            "metadata": os.path.join(case_dir, "metadata.json"),
        }
        return clients_data, eval_artifacts


class CaseDatasetBuilder:
    """
    Build Case A/B datasets as pre-sharded client graphs.
    Case A: synthetic latent mechanism mixtures.
    Case B: real-graph family skew with shared/private tension.
    """

    DEFAULT_OUTPUT = {
        "casea": "synthetic_case_a_smoke",
        "caseb": "synthetic_case_b_smoke",
        "synthetic_case_a_smoke": "synthetic_case_a_smoke",
        "synthetic_case_a_learned_smoke": "synthetic_case_a_learned_smoke",
        "synthetic_case_b_smoke": "synthetic_case_b_smoke",
        "synthetic_case_b_learned_smoke": "synthetic_case_b_learned_smoke",
    }

    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(int(args.seed))

    def _base_dir(self):
        if getattr(self.args, "case_data_dir", None):
            return self.args.case_data_dir
        return self.args.dataset_dir

    def _target_case_name(self):
        key = self.args.dataset.lower()
        return self.DEFAULT_OUTPUT.get(key, key)

    def _target_case_dir(self):
        return os.path.join(self._base_dir(), self._target_case_name())

    def _exists(self, case_dir):
        return len(glob.glob(os.path.join(case_dir, "client_*.pt"))) > 0

    def build_if_needed(self):
        case_dir = self._target_case_dir()
        if self._exists(case_dir) and not bool(
            getattr(self.args, "case_build_force", False)
        ):
            return case_dir

        os.makedirs(case_dir, exist_ok=True)
        dataset_key = self.args.dataset.lower()
        if "caseb" in dataset_key or "synthetic_case_b" in dataset_key:
            self._build_case_b(case_dir)
        else:
            self._build_case_a(case_dir)
        return case_dir

    def _load_base_graph(self, base_name):
        return load_dataset(
            self.args.train_val_test_split, self.args.dataset_dir, base_name
        )

    def _partition_clients(self, base_data):
        clients_nodes = dirichlet_partitioner(
            base_data,
            self.args.num_clients,
            self.args.dirichlet_alpha,
            self.args.least_samples,
            self.args.dirichlet_try_cnt,
        )
        clients_data = [
            get_subgraph_by_node(base_data, clients_nodes[i])
            for i in range(len(clients_nodes))
        ]
        clients_data = [
            split_train_val_test(cd, self.args.train_val_test_split)
            for cd in clients_data
        ]
        return clients_data

    # 四类机制扰动
    # 社区主导   保留同标签边  弱化异标签边
    def _apply_community_dominant(self, data, intensity):
        if data.edge_index.numel() == 0:
            return data
        edge = data.edge_index
        same_label = data.y[edge[0]] == data.y[edge[1]]
        keep_prob = torch.where(
            same_label,
            torch.ones_like(same_label, dtype=torch.float),
            torch.ones_like(same_label, dtype=torch.float) * (1.0 - 0.7 * intensity),
        )
        sampled = torch.rand_like(keep_prob) < keep_prob
        data.edge_index = _normalize_edge_index(edge[:, sampled], data.num_nodes)
        return data

    # 增加跨类边
    def _apply_boundary_dominant(self, data, intensity):
        edge_set = _edge_index_to_set(data.edge_index)
        num_nodes = data.num_nodes
        if num_nodes < 2:
            return data
        add_edges = max(1, int(num_nodes * 2 * intensity))
        for _ in range(add_edges):
            u = int(self.rng.integers(0, num_nodes))
            v = int(self.rng.integers(0, num_nodes))
            if u == v:
                continue
            if int(data.y[u].item()) == int(data.y[v].item()):
                continue
            edge_set.add((u, v))
            edge_set.add((v, u))
        data.edge_index = _normalize_edge_index(
            _edge_set_to_index(edge_set, num_nodes), num_nodes
        )
        return data

    # 增加异类边  这里的实现是随机重连一些边  将原来的邻居替换成标签不同的邻居
    def _apply_heterophily_dominant(self, data, intensity):
        num_nodes = data.num_nodes
        edge_set = _edge_index_to_set(data.edge_index)
        if len(edge_set) == 0:
            return data

        edge_list = list(edge_set)
        rewrite_num = max(1, int(len(edge_list) * 0.3 * intensity))
        picked = self.rng.choice(
            len(edge_list), size=min(rewrite_num, len(edge_list)), replace=False
        )
        for idx in picked:
            u, v = edge_list[int(idx)]
            if (u, v) in edge_set:
                edge_set.remove((u, v))
            candidates = np.where((data.y.cpu().numpy() != int(data.y[u].item())))[0]
            if candidates.size == 0:
                continue
            new_v = int(self.rng.choice(candidates))
            if new_v == u:
                continue
            edge_set.add((u, new_v))
        data.edge_index = _normalize_edge_index(
            _edge_set_to_index(edge_set, num_nodes), num_nodes
        )
        return data

    # 直接加噪声
    def _apply_feature_dominant(self, data, intensity):
        noise_scale = float(getattr(self.args, "case_feature_noise", 0.2))
        noise = torch.randn_like(data.x) * (noise_scale * intensity)
        data.x = data.x + noise
        return data

    def _save_clients(self, clients_data, case_dir, metadata):
        for cid, data in enumerate(clients_data):
            shard_path = os.path.join(case_dir, f"client_{cid:03d}.pt")
            torch.save(data, shard_path)

        metadata_path = os.path.join(case_dir, "metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def _normalize_weights(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        weights = np.clip(weights, 0.0, None)
        s = float(weights.sum())
        if s <= 0:
            return np.ones_like(weights) / len(weights)
        return weights / s

    def _enforce_min_dominance(self, weights, min_dominance):
        weights = self._normalize_weights(weights)
        dom = int(np.argmax(weights))
        min_dominance = float(np.clip(min_dominance, 0.0, 0.98))
        if weights[dom] >= min_dominance:
            return weights

        out = weights.copy()
        rest_sum = max(1e-8, float(out.sum() - out[dom]))
        if rest_sum <= 1e-8:
            out = np.zeros_like(out)
            out[dom] = 1.0
            return out
        scale = (1.0 - min_dominance) / rest_sum
        for i in range(out.shape[0]):
            if i == dom:
                continue
            out[i] = out[i] * scale
        out[dom] = min_dominance
        return self._normalize_weights(out)

    def _sample_case_a_weights(self, client_id, num_mechanisms):
        alpha = float(getattr(self.args, "case_mechanism_alpha", 0.2))
        raw = self.rng.dirichlet(np.ones(num_mechanisms) * alpha)

        # sharpen towards single dominant mechanism
        sharpen = float(
            np.clip(getattr(self.args, "case_a_mix_sharpen", 0.6), 0.0, 1.0)
        )
        dom = int(np.argmax(raw))
        onehot = np.zeros(num_mechanisms, dtype=np.float64)
        onehot[dom] = 1.0
        w = (1.0 - sharpen) * raw + sharpen * onehot

        # optional balanced dominant assignment to avoid one mechanism monopolizing all clients
        if int(getattr(self.args, "case_a_balance_dominant", 1)) == 1:
            target_dom = int(client_id % num_mechanisms)
            balance_strength = float(
                np.clip(getattr(self.args, "case_a_balance_strength", 0.5), 0.0, 1.0)
            )
            target_onehot = np.zeros(num_mechanisms, dtype=np.float64)
            target_onehot[target_dom] = 1.0
            w = (1.0 - balance_strength) * w + balance_strength * target_onehot

        w = self._enforce_min_dominance(
            w,
            min_dominance=float(getattr(self.args, "case_a_min_dominance", 0.55)),
        )
        return w

    def _sample_case_a_weights_with_target(self, client_id, num_mechanisms, target_dom):
        weights = self._sample_case_a_weights(client_id, num_mechanisms)
        target_dom = int(target_dom)
        onehot = np.zeros(num_mechanisms, dtype=np.float64)
        onehot[target_dom] = 1.0
        blend = 0.5
        weights = (1.0 - blend) * weights + blend * onehot
        return self._enforce_min_dominance(
            weights,
            min_dominance=float(getattr(self.args, "case_a_min_dominance", 0.55)),
        )

    def _calc_case_a_node_scores(self, data):
        if bool(getattr(self.args, "case_a_fully_synthetic", False)):
            latent_strength = float(
                getattr(self.args, "case_a_synthetic_latent_strength", 0.8)
            )
            return generate_synthetic_node_scores(data, latent_strength=latent_strength)

        num_nodes = int(data.num_nodes)
        edge_index = _normalize_edge_index(data.edge_index, num_nodes)
        y = data.y.view(-1).long().cpu().numpy()

        heterophily = np.zeros(num_nodes, dtype=np.float32)
        boundary = np.zeros(num_nodes, dtype=np.float32)
        if edge_index.numel() > 0:
            row = edge_index[0].cpu().numpy()
            col = edge_index[1].cpu().numpy()
            neighbors = [[] for _ in range(num_nodes)]
            for src, dst in zip(row.tolist(), col.tolist()):
                neighbors[int(src)].append(int(dst))

            num_classes = int(np.max(y)) + 1 if y.size > 0 else 1
            for i in range(num_nodes):
                nbr = neighbors[i]
                if len(nbr) == 0:
                    continue
                neighbor_labels = y[nbr]
                heterophily[i] = float(np.mean(neighbor_labels != y[i]))
                counts = np.bincount(neighbor_labels, minlength=num_classes).astype(
                    np.float64
                )
                probs = counts / max(1.0, float(counts.sum()))
                valid = probs > 0
                boundary[i] = float(-(probs[valid] * np.log(probs[valid] + 1e-9)).sum())

        community = (1.0 - heterophily).astype(np.float32)

        x_np = data.x.cpu().numpy()
        if x_np.ndim == 1:
            x_np = x_np.reshape(-1, 1)
        n_clusters = int(
            np.clip(getattr(self.args, "case_feature_kmeans_clusters", 4), 1, 16)
        )
        n_clusters = min(n_clusters, max(1, num_nodes))
        if n_clusters == 1:
            feature_cluster = np.zeros(num_nodes, dtype=np.int64)
            feature_score = np.ones(num_nodes, dtype=np.float32)
        else:
            kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=int(getattr(self.args, "seed", 0)),
                n_init=10,
            )
            feature_cluster = kmeans.fit_predict(x_np)
            centers = kmeans.cluster_centers_
            dist2 = np.sum((x_np - centers[feature_cluster]) ** 2, axis=1)
            dmin = float(dist2.min())
            dmax = float(dist2.max())
            if dmax - dmin < 1e-12:
                feature_score = np.ones(num_nodes, dtype=np.float32)
            else:
                feature_score = (1.0 - (dist2 - dmin) / (dmax - dmin)).astype(
                    np.float32
                )

        return {
            "community": community,
            "boundary": boundary,
            "heterophily": heterophily,
            "feature_score": feature_score,
            "feature_cluster": feature_cluster,
        }

    def _take_unassigned(self, candidate_nodes, assigned_set, max_take):
        picked = []
        for node in candidate_nodes:
            node = int(node)
            if node in assigned_set:
                continue
            picked.append(node)
            assigned_set.add(node)
            if len(picked) >= max_take:
                break
        return picked

    def _split_even(self, values, parts):
        parts = max(1, int(parts))
        chunks = [[] for _ in range(parts)]
        for idx, value in enumerate(values):
            chunks[idx % parts].append(int(value))
        return chunks

    def _weights_to_counts(self, weights, total_count):
        total_count = int(max(0, total_count))
        if total_count <= 0:
            return [0, 0, 0, 0]

        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 0.0, None)
        if float(w.sum()) <= 0:
            w = np.ones_like(w) / len(w)
        else:
            w = w / float(w.sum())

        raw = w * float(total_count)
        cnt = np.floor(raw).astype(np.int64)
        left = int(total_count - int(cnt.sum()))
        if left > 0:
            frac_order = np.argsort(-(raw - cnt))
            for i in range(left):
                cnt[int(frac_order[i % len(cnt)])] += 1
        return [int(v) for v in cnt.tolist()]

    def _build_target_sizes(self, num_nodes, num_clients):
        allow_uneven = int(getattr(self.args, "case_allow_uneven_client_size", 1)) == 1
        min_nodes = max(1, int(getattr(self.args, "case_min_nodes_per_client", 50)))
        min_nodes = min(min_nodes, max(1, num_nodes // num_clients))

        if not allow_uneven:
            target_sizes = [num_nodes // num_clients for _ in range(num_clients)]
            for i in range(num_nodes % num_clients):
                target_sizes[i] += 1
            avg_nodes = float(num_nodes) / float(num_clients)
            max_cap = int(
                np.ceil(
                    avg_nodes
                    * float(
                        np.clip(
                            getattr(self.args, "case_max_nodes_per_client_ratio", 1.8),
                            1.0,
                            4.0,
                        )
                    )
                )
            )
            return target_sizes, min_nodes, max(min_nodes, max_cap), "equal"

        base = np.full(num_clients, min_nodes, dtype=np.int64)
        remaining = int(num_nodes - int(base.sum()))
        if remaining < 0:
            target_sizes = [num_nodes // num_clients for _ in range(num_clients)]
            for i in range(num_nodes % num_clients):
                target_sizes[i] += 1
            avg_nodes = float(num_nodes) / float(num_clients)
            max_cap = int(
                np.ceil(
                    avg_nodes
                    * float(
                        np.clip(
                            getattr(self.args, "case_max_nodes_per_client_ratio", 1.8),
                            1.0,
                            4.0,
                        )
                    )
                )
            )
            return target_sizes, min_nodes, max(min_nodes, max_cap), "equal_fallback"

        alpha = float(
            np.clip(getattr(self.args, "case_size_dirichlet_alpha", 0.8), 0.05, 20.0)
        )
        p = self.rng.dirichlet(np.ones(num_clients, dtype=np.float64) * alpha)
        raw = p * float(remaining)
        extra = np.floor(raw).astype(np.int64)
        left = int(remaining - int(extra.sum()))
        if left > 0:
            frac_order = np.argsort(-(raw - extra))
            for i in range(left):
                extra[int(frac_order[i % num_clients])] += 1

        sizes = (base + extra).astype(np.int64)
        avg_nodes = float(num_nodes) / float(num_clients)
        max_ratio = float(
            np.clip(
                getattr(self.args, "case_max_nodes_per_client_ratio", 1.8), 1.0, 4.0
            )
        )
        max_cap = max(min_nodes, int(np.ceil(avg_nodes * max_ratio)))

        for _ in range(num_clients * 4):
            over = np.where(sizes > max_cap)[0]
            under = np.where(sizes < max_cap)[0]
            if over.size == 0 or under.size == 0:
                break
            src = int(over[np.argmax(sizes[over])])
            dst = int(under[np.argmin(sizes[under])])
            if sizes[src] <= max_cap or sizes[dst] >= max_cap:
                break
            sizes[src] -= 1
            sizes[dst] += 1

        return [int(v) for v in sizes.tolist()], min_nodes, int(max_cap), "uneven"

    def _compute_size_fairness(self, sizes):
        arr = np.asarray(sizes, dtype=np.float64)
        if arr.size == 0:
            return {
                "min": 0,
                "max": 0,
                "mean": 0.0,
                "std": 0.0,
                "cv": 0.0,
                "p10": 0.0,
                "p90": 0.0,
                "jain": 0.0,
                "gini": 0.0,
            }
        mean = float(arr.mean())
        std = float(arr.std())
        cv = float(std / max(mean, 1e-12))
        denom = float(arr.size * np.sum(arr * arr))
        jain = float((arr.sum() ** 2) / denom) if denom > 0 else 0.0

        sorted_arr = np.sort(arr)
        n = arr.size
        if n <= 1:
            gini = 0.0
        else:
            index = np.arange(1, n + 1, dtype=np.float64)
            gini = float(
                (np.sum((2 * index - n - 1) * sorted_arr))
                / (n * np.sum(sorted_arr) + 1e-12)
            )

        return {
            "min": int(arr.min()),
            "max": int(arr.max()),
            "mean": mean,
            "std": std,
            "cv": cv,
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
            "jain": jain,
            "gini": gini,
        }

    def _build_case_a_synthetic_base_graph(self, attempt_id=0):
        graph_model = str(
            getattr(self.args, "case_a_synthetic_graph_model", "sbm")
        ).lower()
        num_nodes = int(getattr(self.args, "case_a_synthetic_num_nodes", 2400))
        num_classes = int(getattr(self.args, "case_a_synthetic_num_classes", 7))
        feature_dim = int(getattr(self.args, "case_a_synthetic_feature_dim", 128))
        num_communities = int(getattr(self.args, "case_a_synthetic_num_communities", 4))
        avg_degree = float(getattr(self.args, "case_a_synthetic_avg_degree", 8.0))
        homophily = float(getattr(self.args, "case_a_synthetic_homophily", 0.8))
        feature_noise = float(
            getattr(self.args, "case_a_synthetic_feature_noise", 0.25)
        )
        seed = int(getattr(self.args, "seed", 0)) + int(attempt_id)

        base_data = generate_synthetic_graph(
            graph_model=graph_model,
            num_nodes=num_nodes,
            num_classes=num_classes,
            feature_dim=feature_dim,
            num_communities=num_communities,
            avg_degree=avg_degree,
            homophily=homophily,
            feature_noise=feature_noise,
            split=getattr(self.args, "train_val_test_split", [0.2, 0.4, 0.4]),
            seed=seed,
        )

        synthetic_info = {
            "graph_model": graph_model,
            "num_nodes": int(base_data.num_nodes),
            "num_classes": int(num_classes),
            "feature_dim": int(feature_dim),
            "num_communities": int(num_communities),
            "avg_degree": float(avg_degree),
            "homophily": float(homophily),
            "feature_noise": float(feature_noise),
            "latent_strength": float(
                getattr(self.args, "case_a_synthetic_latent_strength", 0.8)
            ),
            "seed": int(seed),
            "attempt_id": int(attempt_id),
        }
        return base_data, synthetic_info

    def _assemble_case_a_node_allocation(self, base_data, mechanism_names):
        (
            client_nodes,
            oracle_arr,
            score_dict,
            dominant_mech,
            mech_to_clients,
            partition_controls,
        ) = self._build_case_a_node_partition(base_data)

        clients_data = []
        for node_list in client_nodes:
            node_list = sorted(list(set(int(n) for n in node_list)))
            sub_data = get_subgraph_by_node(base_data, node_list)
            sub_data.edge_index = _normalize_edge_index(
                sub_data.edge_index, sub_data.num_nodes
            )
            sub_data = split_train_val_test(sub_data, self.args.train_val_test_split)
            clients_data.append(sub_data)

        node_score_matrix = np.stack(
            [
                score_dict["community"],
                score_dict["boundary"],
                score_dict["heterophily"],
                score_dict["feature_score"],
            ],
            axis=1,
        )
        node_score_min = node_score_matrix.min(axis=0, keepdims=True)
        node_score_max = node_score_matrix.max(axis=0, keepdims=True)
        node_score_norm = (node_score_matrix - node_score_min) / np.maximum(
            node_score_max - node_score_min, 1e-8
        )
        node_score_norm = node_score_norm / np.maximum(
            node_score_norm.sum(axis=1, keepdims=True), 1e-8
        )

        client_nodes_json = {}
        client_summary = []
        actual_sizes = []
        for cid, node_list in enumerate(client_nodes):
            clean_nodes = sorted(list(set(int(n) for n in node_list)))
            client_nodes_json[f"client_{cid:03d}"] = clean_nodes
            actual_sizes.append(int(len(clean_nodes)))

            if len(clean_nodes) == 0:
                soft_ratio = [0.25, 0.25, 0.25, 0.25]
                dominant_by_nodes = "unknown"
            else:
                local_soft = node_score_norm[np.asarray(clean_nodes, dtype=np.int64)]
                local_soft_mean = local_soft.mean(axis=0)
                soft_ratio = [float(v) for v in local_soft_mean.tolist()]
                dominant_by_nodes = mechanism_names[int(np.argmax(local_soft_mean))]

            recalc_scores = self._calc_case_a_node_scores(clients_data[cid])
            recalc_mat = np.stack(
                [
                    recalc_scores["community"],
                    recalc_scores["boundary"],
                    recalc_scores["heterophily"],
                    recalc_scores["feature_score"],
                ],
                axis=1,
            )
            recalc_mat = np.clip(recalc_mat, 0.0, None)
            recalc_mat = recalc_mat / np.maximum(
                recalc_mat.sum(axis=1, keepdims=True), 1e-8
            )
            recalc_ratio = [float(v) for v in recalc_mat.mean(axis=0).tolist()]
            clients_data[cid].node_soft_matrix_recalc = torch.tensor(
                recalc_mat, dtype=torch.float32
            )
            clients_data[cid].node_soft_target_recalc = torch.tensor(
                recalc_ratio, dtype=torch.float32
            )

            client_summary.append(
                {
                    "client_id": int(cid),
                    "num_nodes": int(len(clean_nodes)),
                    "dominant_mechanism_target": mechanism_names[
                        int(dominant_mech[cid])
                    ],
                    "dominant_mechanism_by_node_scores": dominant_by_nodes,
                    "oracle_mixture": [float(v) for v in oracle_arr[cid].tolist()],
                    "node_soft_ratio": {
                        mechanism_names[0]: soft_ratio[0],
                        mechanism_names[1]: soft_ratio[1],
                        mechanism_names[2]: soft_ratio[2],
                        mechanism_names[3]: soft_ratio[3],
                    },
                    "node_soft_ratio_subgraph_recalc": {
                        mechanism_names[0]: recalc_ratio[0],
                        mechanism_names[1]: recalc_ratio[1],
                        mechanism_names[2]: recalc_ratio[2],
                        mechanism_names[3]: recalc_ratio[3],
                    },
                }
            )

        return {
            "clients_data": clients_data,
            "client_nodes": client_nodes,
            "client_nodes_json": client_nodes_json,
            "client_summary": client_summary,
            "actual_sizes": actual_sizes,
            "size_fairness": self._compute_size_fairness(actual_sizes),
            "oracle_arr": oracle_arr,
            "score_dict": score_dict,
            "dominant_mech": dominant_mech,
            "mech_to_clients": mech_to_clients,
            "partition_controls": partition_controls,
        }

    def _score_case_a_quality(self, client_summary, size_fairness, mechanism_names):
        if len(client_summary) == 0:
            return {
                "overall_score": 0.0,
                "coverage_ratio": 0.0,
                "dominance_pass_rate": 0.0,
                "dominance_mean": 0.0,
                "target_balance_score": 0.0,
                "node_soft_balance_score": 0.0,
                "size_fairness_score": 0.0,
            }

        target_counts = {name: 0 for name in mechanism_names}
        node_soft_counts = {name: 0 for name in mechanism_names}
        dominance_vals = []
        min_dom = float(getattr(self.args, "case_a_min_dominance", 0.55))

        for item in client_summary:
            target_dom = str(item.get("dominant_mechanism_target", ""))
            if target_dom in target_counts:
                target_counts[target_dom] += 1

            ratios = item.get("node_soft_ratio", {})
            vals = [float(ratios.get(name, 0.0)) for name in mechanism_names]
            if len(vals) == 0:
                vals = [0.0 for _ in mechanism_names]
            max_idx = int(np.argmax(np.asarray(vals, dtype=np.float64)))
            node_soft_counts[mechanism_names[max_idx]] += 1
            dominance_vals.append(float(max(vals)))

        coverage_ratio = float(
            sum(1 for name in mechanism_names if node_soft_counts[name] > 0)
            / max(1, len(mechanism_names))
        )

        target_arr = np.asarray(list(target_counts.values()), dtype=np.float64)
        target_cv = float(target_arr.std() / max(1e-8, target_arr.mean()))
        target_balance_score = float(1.0 / (1.0 + target_cv))

        node_arr = np.asarray(list(node_soft_counts.values()), dtype=np.float64)
        node_cv = float(node_arr.std() / max(1e-8, node_arr.mean()))
        node_soft_balance_score = float(1.0 / (1.0 + node_cv))

        dominance_vals = np.asarray(dominance_vals, dtype=np.float64)
        dominance_mean = float(dominance_vals.mean())
        dominance_pass_rate = float(np.mean(dominance_vals >= min_dom))

        size_gini = float(size_fairness.get("gini", 1.0))
        size_fairness_score = float(np.clip(1.0 - size_gini, 0.0, 1.0))

        overall = (
            0.35 * dominance_pass_rate
            + 0.20 * dominance_mean
            + 0.20 * coverage_ratio
            + 0.15 * target_balance_score
            + 0.10 * size_fairness_score
        )

        return {
            "overall_score": float(np.clip(overall, 0.0, 1.0)),
            "coverage_ratio": coverage_ratio,
            "dominance_pass_rate": dominance_pass_rate,
            "dominance_mean": dominance_mean,
            "target_balance_score": target_balance_score,
            "node_soft_balance_score": node_soft_balance_score,
            "size_fairness_score": size_fairness_score,
            "target_counts": target_counts,
            "node_soft_dominant_counts": node_soft_counts,
        }

    def _build_case_a_node_partition(self, base_data):
        num_nodes = int(base_data.num_nodes)
        num_clients = max(4, int(getattr(self.args, "num_clients", 8)))
        num_clients = max(1, min(num_clients, num_nodes))
        target_sizes, min_nodes_eff, max_nodes_eff, size_mode = (
            self._build_target_sizes(num_nodes, num_clients)
        )

        scores = self._calc_case_a_node_scores(base_data)
        y = base_data.y.view(-1).long().cpu().numpy()

        comm_rank = np.argsort(-scores["community"]).tolist()
        bound_rank = np.argsort(-scores["boundary"]).tolist()
        hetero_rank = np.argsort(-scores["heterophily"]).tolist()
        feature_rank = np.argsort(-scores["feature_score"]).tolist()

        boundary_q = float(
            np.clip(getattr(self.args, "case_boundary_quantile", 0.75), 0.0, 0.98)
        )
        hetero_q = float(
            np.clip(getattr(self.args, "case_heterophily_quantile", 0.75), 0.0, 0.98)
        )
        feature_comm_q = float(
            np.clip(
                getattr(self.args, "case_feature_community_quantile", 0.65), 0.0, 0.98
            )
        )

        boundary_thr = float(np.quantile(scores["boundary"], boundary_q))
        hetero_thr = float(np.quantile(scores["heterophily"], hetero_q))
        community_high_thr = float(np.quantile(scores["community"], feature_comm_q))
        feature_exclude_ratio = float(np.clip(1.0 - feature_comm_q, 0.0, 0.95))
        feature_exclude_topk = int(round(num_nodes * feature_exclude_ratio))
        community_topk_set = set(comm_rank[:feature_exclude_topk])

        comm_pool = comm_rank[: max(num_nodes // 2, num_clients * 24)]
        boundary_pool = [
            n for n in bound_rank if float(scores["boundary"][n]) >= boundary_thr
        ]
        hetero_pool = [
            n for n in hetero_rank if float(scores["heterophily"][n]) >= hetero_thr
        ]
        boundary_pool = boundary_pool[: max(num_nodes // 2, num_clients * 18)]
        hetero_pool = hetero_pool[: max(num_nodes // 2, num_clients * 18)]

        dominant_mech = [int(i % 4) for i in range(num_clients)]
        mech_to_clients = {0: [], 1: [], 2: [], 3: []}
        for cid, mech_id in enumerate(dominant_mech):
            mech_to_clients[int(mech_id)].append(int(cid))

        candidate_by_client = [[] for _ in range(num_clients)]

        community_clients = mech_to_clients[0]
        if len(community_clients) > 0:
            comm_buckets = [[] for _ in range(len(community_clients))]
            for n in comm_pool:
                bucket_id = int(y[n]) % len(community_clients)
                comm_buckets[bucket_id].append(int(n))
            for idx, cid in enumerate(community_clients):
                candidate_by_client[cid] = comm_buckets[idx]

        boundary_clients = mech_to_clients[1]
        if len(boundary_clients) > 0:
            boundary_splits = self._split_even(boundary_pool, len(boundary_clients))
            for idx, cid in enumerate(boundary_clients):
                candidate_by_client[cid] = boundary_splits[idx]

        hetero_clients = mech_to_clients[2]
        if len(hetero_clients) > 0:
            hetero_splits = self._split_even(hetero_pool, len(hetero_clients))
            for idx, cid in enumerate(hetero_clients):
                candidate_by_client[cid] = hetero_splits[idx]

        feature_clients = mech_to_clients[3]
        feature_cluster = scores["feature_cluster"]
        feature_rank_filtered = [
            n for n in feature_rank if int(n) not in community_topk_set
        ]
        if len(feature_rank_filtered) < max(1, num_nodes // 5):
            feature_rank_filtered = [
                int(n)
                for n in np.argsort(
                    scores["community"] - 0.5 * scores["feature_score"]
                ).tolist()
            ]
        if len(feature_clients) > 0:
            feature_buckets = [[] for _ in range(len(feature_clients))]
            for n in feature_rank_filtered:
                bucket_id = int(feature_cluster[n]) % len(feature_clients)
                feature_buckets[bucket_id].append(int(n))
            for idx, cid in enumerate(feature_clients):
                candidate_by_client[cid] = feature_buckets[idx]

        boundary_rank_strict = [
            n for n in bound_rank if float(scores["boundary"][n]) >= boundary_thr
        ]
        hetero_rank_strict = [
            n for n in hetero_rank if float(scores["heterophily"][n]) >= hetero_thr
        ]

        mech_rankings = [
            comm_rank,
            boundary_rank_strict if len(boundary_rank_strict) > 0 else bound_rank,
            hetero_rank_strict if len(hetero_rank_strict) > 0 else hetero_rank,
            feature_rank_filtered,
        ]

        score_mat = np.stack(
            [
                scores["community"],
                scores["boundary"],
                scores["heterophily"],
                scores["feature_score"],
            ],
            axis=1,
        )
        s_min = score_mat.min(axis=0, keepdims=True)
        s_max = score_mat.max(axis=0, keepdims=True)
        score_norm = (score_mat - s_min) / np.maximum(s_max - s_min, 1e-8)
        primary_mech = np.argmax(score_norm, axis=1)

        primary_rankings = []
        for mech_id in range(4):
            idx = np.where(primary_mech == mech_id)[0]
            if idx.size == 0:
                primary_rankings.append([])
                continue
            ord_idx = idx[np.argsort(-score_norm[idx, mech_id])]
            primary_rankings.append([int(v) for v in ord_idx.tolist()])

        all_rank = np.argsort(
            -(
                scores["community"]
                + scores["boundary"]
                + scores["heterophily"]
                + scores["feature_score"]
            )
        ).tolist()
        all_rank_non_community = np.argsort(
            -(
                scores["boundary"]
                + scores["heterophily"]
                + scores["feature_score"]
                - 0.5 * scores["community"]
            )
        ).tolist()
        all_rank_low_community = np.argsort(scores["community"]).tolist()

        assigned = set()
        client_nodes = [[] for _ in range(num_clients)]
        oracle_weights = []

        for cid in range(num_clients):
            target = target_sizes[cid]
            dom = dominant_mech[cid]
            weights = self._sample_case_a_weights_with_target(cid, 4, dom)
            oracle_weights.append(weights)

            if bool(getattr(self.args, "case_a_fully_synthetic", False)):
                alloc_weights = self._normalize_weights(np.power(weights, 3.0))
            else:
                alloc_weights = weights

            dominant_ratio = float(np.max(weights))
            if bool(getattr(self.args, "case_a_fully_synthetic", False)):
                main_ratio = float(np.clip(0.55 + 0.35 * dominant_ratio, 0.60, 0.85))
            else:
                main_ratio = float(np.clip(0.2 + 0.4 * dominant_ratio, 0.25, 0.55))
            main_take = int(round(target * main_ratio))
            selected = self._take_unassigned(
                candidate_by_client[cid], assigned, max(1, main_take)
            )

            if len(selected) < target:
                remain = target - len(selected)
                mech_quota = self._weights_to_counts(alloc_weights, remain)
                order = [int(x) for x in np.argsort(-alloc_weights).tolist()]
                for mech in order:
                    need = int(mech_quota[mech])
                    if need <= 0:
                        continue
                    selected.extend(
                        self._take_unassigned(primary_rankings[mech], assigned, need)
                    )
                    need = target - len(selected)
                    if need <= 0:
                        break

                if len(selected) < target:
                    remain = target - len(selected)
                    mech_quota2 = self._weights_to_counts(alloc_weights, remain)
                    for mech in order:
                        need = int(mech_quota2[mech])
                        if need <= 0:
                            continue
                        selected.extend(
                            self._take_unassigned(mech_rankings[mech], assigned, need)
                        )
                        if len(selected) >= target:
                            break

            if len(selected) < target:
                if int(dom) == 0:
                    secondary_order = [1, 2, 3]
                else:
                    secondary_order = [m for m in [1, 2, 3, 0] if m != int(dom)]

                for mech in secondary_order:
                    need = target - len(selected)
                    if need <= 0:
                        break
                    selected.extend(
                        self._take_unassigned(mech_rankings[int(mech)], assigned, need)
                    )

            if len(selected) < target:
                fallback_rank = all_rank if int(dom) == 0 else all_rank_non_community
                selected.extend(
                    self._take_unassigned(
                        fallback_rank, assigned, target - len(selected)
                    )
                )

            if len(selected) < target and int(dom) != 0:
                selected.extend(
                    self._take_unassigned(
                        all_rank_low_community, assigned, target - len(selected)
                    )
                )

            if len(selected) < target:
                selected.extend(
                    self._take_unassigned(all_rank, assigned, target - len(selected))
                )

            client_nodes[cid] = selected

        community_cap_ratio = float(
            np.clip(
                getattr(self.args, "case_community_fill_cap_ratio", 1.0),
                0.4,
                1.5,
            )
        )
        community_caps = {
            int(cid): int(np.ceil(target_sizes[int(cid)] * community_cap_ratio))
            for cid in mech_to_clients[0]
        }

        global_hard_caps = {
            int(cid): max(
                int(target_sizes[int(cid)]),
                int(max_nodes_eff),
            )
            for cid in range(num_clients)
        }

        remaining = [n for n in range(num_nodes) if n not in assigned]
        for node in remaining:
            eligible = []
            for cid in range(num_clients):
                if len(client_nodes[cid]) >= global_hard_caps[int(cid)]:
                    continue
                if int(dominant_mech[cid]) == 0:
                    if len(client_nodes[cid]) >= community_caps.get(cid, 10**9):
                        continue
                eligible.append(cid)

            target_cids = eligible if len(eligible) > 0 else list(range(num_clients))
            smallest = int(min(target_cids, key=lambda c: len(client_nodes[c])))
            client_nodes[smallest].append(int(node))

        return (
            client_nodes,
            np.asarray(oracle_weights, dtype=np.float32),
            scores,
            dominant_mech,
            mech_to_clients,
            {
                "boundary_quantile": boundary_q,
                "heterophily_quantile": hetero_q,
                "feature_community_quantile": feature_comm_q,
                "boundary_threshold": boundary_thr,
                "heterophily_threshold": hetero_thr,
                "community_high_threshold": community_high_thr,
                "feature_community_exclude_top_ratio": feature_exclude_ratio,
                "feature_community_exclude_top_k": int(feature_exclude_topk),
                "community_fill_cap_ratio": community_cap_ratio,
                "target_size_mode": size_mode,
                "target_size_min_nodes": int(min_nodes_eff),
                "target_size_max_nodes": int(max_nodes_eff),
                "target_size_mean": float(np.mean(target_sizes)),
                "target_sizes": [int(v) for v in target_sizes],
                "allocation_mode": "mechanism_quota_primary_then_secondary",
            },
        )

    ####
    def _build_case_a(self, case_dir):
        mode = str(
            getattr(self.args, "case_a_generation_mode", "node_allocation")
        ).lower()
        fully_synthetic = bool(getattr(self.args, "case_a_fully_synthetic", False))
        synthetic_info = None

        if fully_synthetic:
            clients_per_mech = int(
                max(1, getattr(self.args, "case_a_synthetic_clients_per_mechanism", 4))
            )
            target_clients = max(4, clients_per_mech * 4)
            self.args.num_clients = int(target_clients)
            if mode != "node_allocation":
                print(
                    "case_a_fully_synthetic currently supports node_allocation only; overriding mode to node_allocation."
                )
                mode = "node_allocation"
            base_name = (
                "fully_synthetic_"
                + str(getattr(self.args, "case_a_synthetic_graph_model", "sbm")).lower()
            )
            base_data = None
        else:
            base_name = getattr(self.args, "case_a_base_dataset", "cora")
            base_data = self._load_base_graph(base_name)

        mechanism_names = [
            "community_dominant",
            "boundary_dominant",
            "heterophily_dominant",
            "feature_dominant",
        ]

        if mode == "perturbation":
            if base_data is None:
                base_data, synthetic_info = self._build_case_a_synthetic_base_graph(
                    attempt_id=0
                )
            clients_data = self._partition_clients(base_data)
            oracle_weights = []
            for cid, data in enumerate(clients_data):
                weights = self._sample_case_a_weights(cid, num_mechanisms=4)
                oracle_weights.append(weights)

                data = self._apply_community_dominant(data, float(weights[0]))
                data = self._apply_boundary_dominant(data, float(weights[1]))
                data = self._apply_heterophily_dominant(data, float(weights[2]))
                data = self._apply_feature_dominant(data, float(weights[3]))
                data.edge_index = _normalize_edge_index(data.edge_index, data.num_nodes)
                clients_data[cid] = data

            oracle_arr = np.asarray(oracle_weights, dtype=np.float32)
            np.savez(
                os.path.join(case_dir, "oracle_case_a_eval.npz"),
                mechanism_names=np.asarray(mechanism_names),
                oracle_mixture=oracle_arr,
            )

            dominant_idx = np.argmax(oracle_arr, axis=1)
            dominant_mechanism_by_client = [
                mechanism_names[int(i)] for i in dominant_idx.tolist()
            ]
            dominant_counts = {
                mechanism_names[i]: int((dominant_idx == i).sum())
                for i in range(len(mechanism_names))
            }

            metadata = {
                "case": "A",
                "base_dataset": base_name,
                "num_clients": len(clients_data),
                "mechanism_names": mechanism_names,
                "oracle_case_a_eval": "oracle_case_a_eval.npz",
                "learned_case_a_eval": "learned_case_a_eval.npz",
                "dominant_mechanism_by_client": dominant_mechanism_by_client,
                "dominant_mechanism_counts": dominant_counts,
                "generation_controls": {
                    "case_a_generation_mode": mode,
                    "case_a_fully_synthetic": int(fully_synthetic),
                    "case_mechanism_alpha": float(
                        getattr(self.args, "case_mechanism_alpha", 0.2)
                    ),
                    "case_a_mix_sharpen": float(
                        getattr(self.args, "case_a_mix_sharpen", 0.6)
                    ),
                    "case_a_min_dominance": float(
                        getattr(self.args, "case_a_min_dominance", 0.55)
                    ),
                    "case_a_balance_dominant": int(
                        getattr(self.args, "case_a_balance_dominant", 1)
                    ),
                    "case_a_balance_strength": float(
                        getattr(self.args, "case_a_balance_strength", 0.5)
                    ),
                },
                "generation_source": (
                    "fully_synthetic" if fully_synthetic else "base_dataset"
                ),
                "synthetic_generation_info": synthetic_info,
                "partition_strategy": "legacy_perturbation",
                "note": "Full oracle_mixture matrix is stored in oracle_case_a_eval.npz",
            }
            self._save_clients(clients_data, case_dir, metadata)
            return

        if fully_synthetic:
            max_retries = int(
                max(1, getattr(self.args, "case_a_quality_max_retries", 6))
            )
            min_score = float(getattr(self.args, "case_a_quality_min_score", 0.6))
            best_pkg = None
            best_score = -1.0

            for attempt in range(max_retries):
                candidate_data, candidate_info = (
                    self._build_case_a_synthetic_base_graph(attempt_id=attempt)
                )
                pkg = self._assemble_case_a_node_allocation(
                    candidate_data, mechanism_names
                )
                quality = self._score_case_a_quality(
                    pkg["client_summary"], pkg["size_fairness"], mechanism_names
                )
                pkg["synthetic_info"] = candidate_info
                pkg["data_quality"] = quality

                score = float(quality["overall_score"])
                if best_pkg is None or score > best_score:
                    best_pkg = pkg
                    best_score = score

                print(
                    "Synthetic Case A attempt "
                    + str(attempt + 1)
                    + "/"
                    + str(max_retries)
                    + " quality="
                    + f"{score:.4f}"
                )

                if (
                    score >= min_score
                    and float(quality["coverage_ratio"]) >= 1.0
                    and float(quality["dominance_pass_rate"]) >= 0.95
                ):
                    break

            package = best_pkg
            synthetic_info = package["synthetic_info"]
            data_quality = package["data_quality"]
        else:
            package = self._assemble_case_a_node_allocation(base_data, mechanism_names)
            synthetic_info = None
            data_quality = self._score_case_a_quality(
                package["client_summary"], package["size_fairness"], mechanism_names
            )

        clients_data = package["clients_data"]
        client_nodes = package["client_nodes"]
        client_nodes_json = package["client_nodes_json"]
        client_summary = package["client_summary"]
        size_fairness = package["size_fairness"]
        oracle_arr = package["oracle_arr"]
        score_dict = package["score_dict"]
        dominant_mech = package["dominant_mech"]
        mech_to_clients = package["mech_to_clients"]
        partition_controls = package["partition_controls"]

        _dump_json_file(
            os.path.join(case_dir, "case_a_client_nodes.json"),
            {
                "case": "A",
                "base_dataset": base_name,
                "num_clients": int(len(client_nodes)),
                "client_nodes": client_nodes_json,
            },
        )
        _dump_json_file(
            os.path.join(case_dir, "case_a_client_summary.json"),
            {
                "case": "A",
                "base_dataset": base_name,
                "generation_source": (
                    "fully_synthetic" if fully_synthetic else "base_dataset"
                ),
                "mechanism_names": mechanism_names,
                "num_clients": int(len(client_summary)),
                "node_size_fairness": size_fairness,
                "data_quality": data_quality,
                "clients": client_summary,
            },
        )

        np.savez(
            os.path.join(case_dir, "oracle_case_a_eval.npz"),
            mechanism_names=np.asarray(mechanism_names),
            oracle_mixture=oracle_arr,
        )

        dominant_idx = np.argmax(oracle_arr, axis=1)
        dominant_mechanism_by_client = [
            mechanism_names[int(i)] for i in dominant_idx.tolist()
        ]
        dominant_counts = {
            mechanism_names[i]: int((dominant_idx == i).sum())
            for i in range(len(mechanism_names))
        }

        metadata = {
            "case": "A",
            "base_dataset": base_name,
            "num_clients": len(clients_data),
            "mechanism_names": mechanism_names,
            "oracle_case_a_eval": "oracle_case_a_eval.npz",
            "learned_case_a_eval": "learned_case_a_eval.npz",
            "dominant_mechanism_by_client": dominant_mechanism_by_client,
            "dominant_mechanism_counts": dominant_counts,
            "generation_controls": {
                "case_a_generation_mode": mode,
                "case_a_fully_synthetic": int(fully_synthetic),
                "case_a_synthetic_graph_model": str(
                    getattr(self.args, "case_a_synthetic_graph_model", "sbm")
                ),
                "case_a_synthetic_clients_per_mechanism": int(
                    getattr(self.args, "case_a_synthetic_clients_per_mechanism", 4)
                ),
                "case_a_synthetic_latent_strength": float(
                    getattr(self.args, "case_a_synthetic_latent_strength", 0.8)
                ),
                "case_mechanism_alpha": float(
                    getattr(self.args, "case_mechanism_alpha", 0.2)
                ),
                "case_a_mix_sharpen": float(
                    getattr(self.args, "case_a_mix_sharpen", 0.6)
                ),
                "case_a_min_dominance": float(
                    getattr(self.args, "case_a_min_dominance", 0.55)
                ),
                "case_a_balance_dominant": int(
                    getattr(self.args, "case_a_balance_dominant", 1)
                ),
                "case_a_balance_strength": float(
                    getattr(self.args, "case_a_balance_strength", 0.5)
                ),
                "case_boundary_quantile": float(
                    getattr(self.args, "case_boundary_quantile", 0.75)
                ),
                "case_heterophily_quantile": float(
                    getattr(self.args, "case_heterophily_quantile", 0.75)
                ),
                "case_feature_community_quantile": float(
                    getattr(self.args, "case_feature_community_quantile", 0.65)
                ),
                "case_community_fill_cap_ratio": float(
                    getattr(self.args, "case_community_fill_cap_ratio", 1.0)
                ),
                "case_allow_uneven_client_size": int(
                    getattr(self.args, "case_allow_uneven_client_size", 1)
                ),
                "case_min_nodes_per_client": int(
                    getattr(self.args, "case_min_nodes_per_client", 50)
                ),
                "case_max_nodes_per_client_ratio": float(
                    getattr(self.args, "case_max_nodes_per_client_ratio", 1.8)
                ),
                "case_size_dirichlet_alpha": float(
                    getattr(self.args, "case_size_dirichlet_alpha", 0.8)
                ),
                "case_feature_kmeans_clusters": int(
                    getattr(self.args, "case_feature_kmeans_clusters", 4)
                ),
            },
            "generation_source": (
                "fully_synthetic" if fully_synthetic else "base_dataset"
            ),
            "synthetic_generation_info": synthetic_info,
            "partition_strategy": "score_based_node_assignment_without_graph_perturbation",
            "auto_grouping": {
                mechanism_names[0]: [int(x) for x in mech_to_clients[0]],
                mechanism_names[1]: [int(x) for x in mech_to_clients[1]],
                mechanism_names[2]: [int(x) for x in mech_to_clients[2]],
                mechanism_names[3]: [int(x) for x in mech_to_clients[3]],
            },
            "client_summary_json": "case_a_client_summary.json",
            "client_nodes_json": "case_a_client_nodes.json",
            "score_summary": {
                "community_mean": float(np.mean(score_dict["community"])),
                "boundary_mean": float(np.mean(score_dict["boundary"])),
                "heterophily_mean": float(np.mean(score_dict["heterophily"])),
                "feature_score_mean": float(np.mean(score_dict["feature_score"])),
            },
            "node_size_fairness": size_fairness,
            "data_quality": data_quality,
            "partition_controls": partition_controls,
            "note": "Full oracle_mixture matrix is stored in oracle_case_a_eval.npz",
        }
        self._save_clients(clients_data, case_dir, metadata)

    def _family_topology_transform(self, data, family_id):
        edge_set = _edge_index_to_set(data.edge_index)
        num_nodes = data.num_nodes
        if len(edge_set) == 0:
            return data

        topo_skew = float(getattr(self.args, "case_topology_rewire", 0.2))
        drop_ratio = topo_skew * (0.4 + 0.2 * family_id)
        add_ratio = topo_skew * (0.3 + 0.15 * family_id)

        edge_list = list(edge_set)
        drop_num = min(len(edge_list), int(len(edge_list) * drop_ratio))
        if drop_num > 0:
            drop_idx = self.rng.choice(len(edge_list), size=drop_num, replace=False)
            for idx in drop_idx:
                u, v = edge_list[int(idx)]
                if (u, v) in edge_set:
                    edge_set.remove((u, v))

        add_num = max(1, int(num_nodes * add_ratio))
        for _ in range(add_num):
            u = int(self.rng.integers(0, num_nodes))
            v = int(self.rng.integers(0, num_nodes))
            if u == v:
                continue
            edge_set.add((u, v))
            edge_set.add((v, u))

        data.edge_index = _normalize_edge_index(
            _edge_set_to_index(edge_set, num_nodes), num_nodes
        )
        return data

    def _family_feature_transform(self, data, family_id):
        base_noise = float(getattr(self.args, "case_feature_noise", 0.2))
        scale = 0.5 + 0.4 * family_id
        data.x = data.x + torch.randn_like(data.x) * (base_noise * scale)
        return data

    def _build_case_b(self, case_dir):
        base_name = getattr(self.args, "case_b_base_dataset", "texas")
        base_data = self._load_base_graph(base_name)
        clients_data = self._partition_clients(base_data)

        num_families = int(getattr(self.args, "case_num_families", 3))
        num_families = max(2, min(num_families, max(2, len(clients_data))))

        family_ids = []
        for cid, data in enumerate(clients_data):
            family_id = cid % num_families
            family_ids.append(family_id)

            data = self._family_topology_transform(data, family_id)
            data = self._family_feature_transform(data, family_id)
            data.edge_index = _normalize_edge_index(data.edge_index, data.num_nodes)
            clients_data[cid] = data

        family_matrix = np.eye(num_families, dtype=np.float32)[np.asarray(family_ids)]
        learned_matrix = np.clip(
            family_matrix + self.rng.normal(0.0, 0.05, size=family_matrix.shape),
            0.0,
            1.0,
        )
        learned_matrix = learned_matrix / np.maximum(
            learned_matrix.sum(axis=1, keepdims=True), 1e-8
        )

        np.savez(
            os.path.join(case_dir, "oracle_case_b_eval.npz"),
            family_id=np.asarray(family_ids, dtype=np.int64),
            family_onehot=family_matrix,
        )
        np.savez(
            os.path.join(case_dir, "learned_case_b_eval.npz"),
            learned_family=learned_matrix.astype(np.float32),
        )

        metadata = {
            "case": "B",
            "base_dataset": base_name,
            "num_clients": len(clients_data),
            "num_families": num_families,
            "family_id": [int(x) for x in family_ids],
        }
        self._save_clients(clients_data, case_dir, metadata)

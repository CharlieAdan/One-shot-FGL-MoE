import csv
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _safe_corr(x, y, method="pearson"):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return 0.0
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    if method == "spearman":
        value = spearmanr(x, y).correlation
    else:
        value = pearsonr(x, y)[0]
    if value is None or not np.isfinite(value):
        return 0.0
    return float(value)


def _dominant_label(matrix):
    if matrix.size == 0:
        return np.asarray([], dtype=np.int64)
    return np.argmax(matrix, axis=1).astype(np.int64)


class CaseAEvaluator:
    def __init__(self, case_dir, logger=None):
        self.case_dir = case_dir
        self.logger = logger
        self.oracle_file = os.path.join(case_dir, "oracle_case_a_eval.npz")
        self.learned_file = os.path.join(case_dir, "learned_case_a_eval.npz")
        self.loaded = False
        self.oracle_mixture = None
        self.mechanism_names = None

    def is_ready(self):
        return self.case_dir is not None and os.path.isfile(self.oracle_file)

    def _load_oracle(self):
        if self.loaded:
            return
        data = np.load(self.oracle_file, allow_pickle=True)
        self.oracle_mixture = data["oracle_mixture"].astype(np.float32)
        if "mechanism_names" in data:
            self.mechanism_names = np.asarray(data["mechanism_names"], dtype=object)
        else:
            self.mechanism_names = np.asarray(["m0", "m1", "m2", "m3"], dtype=object)
        self.loaded = True

    def _routing_oracle_metrics(self, routing_signature, oracle_mixture):
        num_experts = routing_signature.shape[1]
        num_mechanisms = oracle_mixture.shape[1]

        pearson_mat = np.zeros((num_experts, num_mechanisms), dtype=np.float32)
        spearman_mat = np.zeros((num_experts, num_mechanisms), dtype=np.float32)
        for e in range(num_experts):
            for m in range(num_mechanisms):
                pearson_mat[e, m] = _safe_corr(
                    routing_signature[:, e], oracle_mixture[:, m], method="pearson"
                )
                spearman_mat[e, m] = _safe_corr(
                    routing_signature[:, e], oracle_mixture[:, m], method="spearman"
                )

        # abs alignment: dependency strength
        ridx_abs, cidx_abs = linear_sum_assignment(-np.abs(pearson_mat))
        aligned_pairs_abs = np.stack([ridx_abs, cidx_abs], axis=1).astype(np.int64)
        aligned_abs_pearson = (
            float(np.mean(np.abs(pearson_mat[ridx_abs, cidx_abs])))
            if aligned_pairs_abs.size > 0
            else 0.0
        )
        aligned_abs_spearman = (
            float(np.mean(np.abs(spearman_mat[ridx_abs, cidx_abs])))
            if aligned_pairs_abs.size > 0
            else 0.0
        )

        # signed alignment: mechanism-consistent direction
        ridx_signed, cidx_signed = linear_sum_assignment(-pearson_mat)
        aligned_pairs_signed = np.stack([ridx_signed, cidx_signed], axis=1).astype(
            np.int64
        )
        aligned_signed_pearson = (
            float(np.mean(pearson_mat[ridx_signed, cidx_signed]))
            if aligned_pairs_signed.size > 0
            else 0.0
        )
        aligned_signed_spearman = (
            float(np.mean(spearman_mat[ridx_signed, cidx_signed]))
            if aligned_pairs_signed.size > 0
            else 0.0
        )

        signed_vals = (
            pearson_mat[ridx_signed, cidx_signed]
            if aligned_pairs_signed.size > 0
            else np.asarray([], dtype=np.float32)
        )
        positive_pair_ratio = (
            float(np.mean(signed_vals > 0.0)) if signed_vals.size > 0 else 0.0
        )
        negative_pair_ratio = (
            float(np.mean(signed_vals < 0.0)) if signed_vals.size > 0 else 0.0
        )

        routing_label = _dominant_label(routing_signature)
        oracle_label = _dominant_label(oracle_mixture)

        map_abs = {int(r): int(c) for r, c in aligned_pairs_abs.tolist()}
        pred_abs = np.asarray(
            [map_abs.get(int(x), -1) for x in routing_label], dtype=np.int64
        )
        valid_abs = pred_abs >= 0
        aligned_acc_abs = (
            float((pred_abs[valid_abs] == oracle_label[valid_abs]).mean())
            if np.any(valid_abs)
            else 0.0
        )

        map_signed = {int(r): int(c) for r, c in aligned_pairs_signed.tolist()}
        pred_signed = np.asarray(
            [map_signed.get(int(x), -1) for x in routing_label], dtype=np.int64
        )
        valid_signed = pred_signed >= 0
        aligned_acc_signed = (
            float((pred_signed[valid_signed] == oracle_label[valid_signed]).mean())
            if np.any(valid_signed)
            else 0.0
        )

        ari = (
            float(adjusted_rand_score(oracle_label, routing_label))
            if oracle_label.size > 1
            else 0.0
        )
        nmi = (
            float(normalized_mutual_info_score(oracle_label, routing_label))
            if oracle_label.size > 1
            else 0.0
        )

        return {
            "pearson_matrix": pearson_mat,
            "spearman_matrix": spearman_mat,
            "aligned_pairs_abs": aligned_pairs_abs,
            "aligned_pairs_signed": aligned_pairs_signed,
            "aligned_abs_pearson": aligned_abs_pearson,
            "aligned_abs_spearman": aligned_abs_spearman,
            "aligned_signed_pearson": aligned_signed_pearson,
            "aligned_signed_spearman": aligned_signed_spearman,
            "positive_pair_ratio": positive_pair_ratio,
            "negative_pair_ratio": negative_pair_ratio,
            "routing_aligned_acc_abs": aligned_acc_abs,
            "routing_aligned_acc_signed": aligned_acc_signed,
            "routing_ari": ari,
            "routing_nmi": nmi,
            "routing_label": routing_label,
            "oracle_label": oracle_label,
        }

    def _expert_slot_purity(self, routing_signature, oracle_label):
        num_clients = oracle_label.shape[0]
        if num_clients == 0:
            return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.int64)
        num_experts = routing_signature.shape[1]
        num_mech = int(oracle_label.max()) + 1 if oracle_label.size > 0 else 0
        purity = np.zeros(num_experts, dtype=np.float32)
        majority = np.full(num_experts, -1, dtype=np.int64)

        for e in range(num_experts):
            counts = np.zeros(num_mech, dtype=np.float64)
            for c in range(num_clients):
                counts[int(oracle_label[c])] += float(routing_signature[c, e])
            best = int(np.argmax(counts)) if counts.size > 0 else -1
            majority[e] = best
            total = float(counts.sum())
            purity[e] = float(counts[best] / total) if total > 0 and best >= 0 else 0.0
        return purity, majority

    def _cluster_matching_metrics(
        self, cluster_member_meta, oracle_label_by_cid, num_mechanisms
    ):
        if cluster_member_meta is None or len(cluster_member_meta) == 0:
            return 0.0, 0.0, np.zeros((0, num_mechanisms), dtype=np.int64)

        contingency = np.zeros(
            (len(cluster_member_meta), num_mechanisms), dtype=np.int64
        )
        weighted_purity_num = 0
        weighted_purity_den = 0

        for cluster_id, members in enumerate(cluster_member_meta):
            labels = []
            for member in members:
                cid = int(member.get("client_id", -1))
                if cid in oracle_label_by_cid:
                    labels.append(int(oracle_label_by_cid[cid]))
            if len(labels) == 0:
                continue
            for lb in labels:
                contingency[cluster_id, lb] += 1
            weighted_purity_num += int(np.max(contingency[cluster_id]))
            weighted_purity_den += int(len(labels))

        cluster_purity = float(weighted_purity_num / max(weighted_purity_den, 1))
        if contingency.size == 0:
            return cluster_purity, 0.0, contingency

        ridx, cidx = linear_sum_assignment(-contingency)
        matching_acc = float(
            contingency[ridx, cidx].sum() / max(int(contingency.sum()), 1)
        )
        return cluster_purity, matching_acc, contingency

    def _write_human_readable_outputs(
        self,
        client_ids,
        routing_signature,
        oracle_subset,
        routing_metrics,
        slot_purity,
        slot_majority,
        contingency,
        metrics,
        full_payload,
    ):
        summary_json = os.path.join(self.case_dir, "learned_case_a_eval_summary.json")
        full_json = os.path.join(self.case_dir, "learned_case_a_eval_full.json")
        routing_csv = os.path.join(
            self.case_dir, "learned_case_a_routing_vs_oracle.csv"
        )
        corr_csv = os.path.join(
            self.case_dir, "learned_case_a_expert_mechanism_corr.csv"
        )
        cluster_csv = os.path.join(
            self.case_dir, "learned_case_a_cluster_contingency.csv"
        )

        mechanism_names = [str(x) for x in self.mechanism_names.tolist()]
        num_experts = int(routing_signature.shape[1])
        num_mechanisms = int(oracle_subset.shape[1])

        with open(routing_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            header = ["client_id"]
            header += [f"oracle_{name}" for name in mechanism_names]
            header += [f"routing_expert_{i}" for i in range(num_experts)]
            header += ["oracle_label", "routing_label"]
            writer.writerow(header)
            for i in range(client_ids.shape[0]):
                row = [int(client_ids[i])]
                row += [float(v) for v in oracle_subset[i].tolist()]
                row += [float(v) for v in routing_signature[i].tolist()]
                row += [
                    int(routing_metrics["oracle_label"][i]),
                    int(routing_metrics["routing_label"][i]),
                ]
                writer.writerow(row)

        with open(corr_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["expert_id", "mechanism_id", "mechanism_name", "pearson", "spearman"]
            )
            pearson_mat = routing_metrics["pearson_matrix"]
            spearman_mat = routing_metrics["spearman_matrix"]
            for e in range(num_experts):
                for m in range(num_mechanisms):
                    writer.writerow(
                        [
                            int(e),
                            int(m),
                            mechanism_names[m],
                            float(pearson_mat[e, m]),
                            float(spearman_mat[e, m]),
                        ]
                    )

        with open(cluster_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            header = ["cluster_id"] + [
                f"mechanism_{i}_{mechanism_names[i]}" for i in range(num_mechanisms)
            ]
            writer.writerow(header)
            for c in range(contingency.shape[0]):
                writer.writerow([int(c)] + [int(v) for v in contingency[c].tolist()])

        aligned_pairs_readable = []
        aligned_pairs = routing_metrics["aligned_pairs_signed"]
        for k in range(aligned_pairs.shape[0]):
            e = int(aligned_pairs[k, 0])
            m = int(aligned_pairs[k, 1])
            aligned_pairs_readable.append(
                {
                    "expert_id": e,
                    "mechanism_id": m,
                    "mechanism_name": mechanism_names[m],
                    "pearson": float(routing_metrics["pearson_matrix"][e, m]),
                    "spearman": float(routing_metrics["spearman_matrix"][e, m]),
                }
            )

        slot_readable = []
        for e in range(slot_purity.shape[0]):
            major = int(slot_majority[e])
            slot_readable.append(
                {
                    "expert_id": int(e),
                    "purity": float(slot_purity[e]),
                    "majority_mechanism_id": major,
                    "majority_mechanism_name": (
                        mechanism_names[major]
                        if 0 <= major < len(mechanism_names)
                        else "unknown"
                    ),
                }
            )

        summary = {
            "case": "A",
            "npz": "learned_case_a_eval.npz",
            "metrics": {k: float(v) for k, v in metrics.items()},
            "aligned_pairs_signed": aligned_pairs_readable,
            "expert_slot": slot_readable,
            "files": {
                "routing_vs_oracle_csv": os.path.basename(routing_csv),
                "expert_mechanism_corr_csv": os.path.basename(corr_csv),
                "cluster_contingency_csv": os.path.basename(cluster_csv),
                "full_json": os.path.basename(full_json),
            },
        }
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        with open(full_json, "w", encoding="utf-8") as f:
            json.dump(full_payload, f, ensure_ascii=False, indent=2)

        return {
            "summary_json": summary_json,
            "full_json": full_json,
            "routing_csv": routing_csv,
            "corr_csv": corr_csv,
            "cluster_csv": cluster_csv,
        }

    def evaluate_and_export(self, uploads, bank):
        if not self.is_ready() or len(uploads) == 0:
            return None
        self._load_oracle()

        client_ids = np.asarray([int(u["client_id"]) for u in uploads], dtype=np.int64)
        valid_mask = (client_ids >= 0) & (client_ids < self.oracle_mixture.shape[0])
        if not np.any(valid_mask):
            return None

        uploads = [uploads[i] for i in range(len(uploads)) if bool(valid_mask[i])]
        client_ids = client_ids[valid_mask]

        routing_signature = np.stack(
            [u["routing_signature"].numpy() for u in uploads], axis=0
        ).astype(np.float32)
        expert_prototypes = np.stack(
            [u["expert_prototypes"].numpy() for u in uploads], axis=0
        ).astype(np.float32)
        oracle_subset = self.oracle_mixture[client_ids]

        routing_metrics = self._routing_oracle_metrics(routing_signature, oracle_subset)
        slot_purity, slot_majority = self._expert_slot_purity(
            routing_signature, routing_metrics["oracle_label"]
        )

        oracle_label_by_cid = {
            int(cid): int(lb)
            for cid, lb in zip(
                client_ids.tolist(), routing_metrics["oracle_label"].tolist()
            )
        }
        bank_members = getattr(bank, "cluster_member_meta", None)
        cluster_purity, matching_acc, contingency = self._cluster_matching_metrics(
            bank_members,
            oracle_label_by_cid,
            num_mechanisms=oracle_subset.shape[1],
        )

        bank_prototypes = (
            None
            if getattr(bank, "prototypes", None) is None
            else bank.prototypes.numpy().astype(np.float32)
        )

        np.savez(
            self.learned_file,
            client_ids=client_ids,
            mechanism_names=self.mechanism_names,
            oracle_mixture=oracle_subset.astype(np.float32),
            oracle_label=routing_metrics["oracle_label"].astype(np.int64),
            routing_signature=routing_signature,
            routing_label=routing_metrics["routing_label"].astype(np.int64),
            expert_prototypes=expert_prototypes,
            pearson_matrix=routing_metrics["pearson_matrix"],
            spearman_matrix=routing_metrics["spearman_matrix"],
            aligned_pairs_abs=routing_metrics["aligned_pairs_abs"].astype(np.int64),
            aligned_pairs_signed=routing_metrics["aligned_pairs_signed"].astype(
                np.int64
            ),
            aligned_abs_pearson=np.asarray(
                [routing_metrics["aligned_abs_pearson"]], dtype=np.float32
            ),
            aligned_abs_spearman=np.asarray(
                [routing_metrics["aligned_abs_spearman"]], dtype=np.float32
            ),
            aligned_signed_pearson=np.asarray(
                [routing_metrics["aligned_signed_pearson"]], dtype=np.float32
            ),
            aligned_signed_spearman=np.asarray(
                [routing_metrics["aligned_signed_spearman"]], dtype=np.float32
            ),
            positive_pair_ratio=np.asarray(
                [routing_metrics["positive_pair_ratio"]], dtype=np.float32
            ),
            negative_pair_ratio=np.asarray(
                [routing_metrics["negative_pair_ratio"]], dtype=np.float32
            ),
            routing_aligned_acc=np.asarray(
                [routing_metrics["routing_aligned_acc_signed"]], dtype=np.float32
            ),
            routing_aligned_acc_abs=np.asarray(
                [routing_metrics["routing_aligned_acc_abs"]], dtype=np.float32
            ),
            routing_ari=np.asarray([routing_metrics["routing_ari"]], dtype=np.float32),
            routing_nmi=np.asarray([routing_metrics["routing_nmi"]], dtype=np.float32),
            expert_slot_purity=slot_purity,
            expert_slot_majority=slot_majority,
            cluster_purity=np.asarray([cluster_purity], dtype=np.float32),
            cluster_matching_acc=np.asarray([matching_acc], dtype=np.float32),
            cluster_contingency=contingency.astype(np.int64),
            bank_prototypes=(
                bank_prototypes
                if bank_prototypes is not None
                else np.zeros((0, 0), dtype=np.float32)
            ),
        )

        metrics = {
            "routing_aligned_acc": routing_metrics["routing_aligned_acc_signed"],
            "routing_aligned_acc_abs": routing_metrics["routing_aligned_acc_abs"],
            "routing_ari": routing_metrics["routing_ari"],
            "routing_nmi": routing_metrics["routing_nmi"],
            "aligned_abs_pearson": routing_metrics["aligned_abs_pearson"],
            "aligned_abs_spearman": routing_metrics["aligned_abs_spearman"],
            "aligned_signed_pearson": routing_metrics["aligned_signed_pearson"],
            "aligned_signed_spearman": routing_metrics["aligned_signed_spearman"],
            "positive_pair_ratio": routing_metrics["positive_pair_ratio"],
            "negative_pair_ratio": routing_metrics["negative_pair_ratio"],
            "cluster_purity": cluster_purity,
            "cluster_matching_acc": matching_acc,
        }

        full_payload = {
            "routing_signature": routing_signature.tolist(),
            "oracle_mixture": oracle_subset.tolist(),
            "pearson_matrix": routing_metrics["pearson_matrix"].tolist(),
            "spearman_matrix": routing_metrics["spearman_matrix"].tolist(),
            "aligned_pairs_abs": routing_metrics["aligned_pairs_abs"].tolist(),
            "aligned_pairs_signed": routing_metrics["aligned_pairs_signed"].tolist(),
            "routing_label": routing_metrics["routing_label"].tolist(),
            "oracle_label": routing_metrics["oracle_label"].tolist(),
            "expert_slot_purity": slot_purity.tolist(),
            "expert_slot_majority": slot_majority.tolist(),
            "cluster_contingency": contingency.tolist(),
            "cluster_purity": float(cluster_purity),
            "cluster_matching_acc": float(matching_acc),
            "metrics": {k: float(v) for k, v in metrics.items()},
        }

        human_outputs = self._write_human_readable_outputs(
            client_ids=client_ids,
            routing_signature=routing_signature,
            oracle_subset=oracle_subset,
            routing_metrics=routing_metrics,
            slot_purity=slot_purity,
            slot_majority=slot_majority,
            contingency=contingency,
            metrics=metrics,
            full_payload=full_payload,
        )

        if self.logger is not None:
            self.logger.write_message(
                "case_a_eval routing_aligned_acc : "
                + format(metrics["routing_aligned_acc"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval routing_aligned_acc_abs : "
                + format(metrics["routing_aligned_acc_abs"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval routing_ari : " + format(metrics["routing_ari"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval routing_nmi : " + format(metrics["routing_nmi"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval aligned_abs_pearson : "
                + format(metrics["aligned_abs_pearson"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval aligned_signed_pearson : "
                + format(metrics["aligned_signed_pearson"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval positive_pair_ratio : "
                + format(metrics["positive_pair_ratio"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval cluster_purity : "
                + format(metrics["cluster_purity"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval cluster_matching_acc : "
                + format(metrics["cluster_matching_acc"], ".4f")
            )
            self.logger.write_message(
                "case_a_eval summary_json : "
                + os.path.basename(human_outputs["summary_json"])
            )
            self.logger.write_message(
                "case_a_eval full_json : "
                + os.path.basename(human_outputs["full_json"])
            )

        result = dict(metrics)
        result["case_matrices"] = full_payload
        return result

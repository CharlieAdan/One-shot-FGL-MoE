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


def _aligned_pair_significance(routing_signature, reference_mixture, aligned_pairs):
    if aligned_pairs is None or aligned_pairs.size == 0:
        return {
            "corr_threshold": 0.3,
            "pvalue_threshold": 0.05,
            "significant_pair_count": 0,
            "significant_pair_rate": 0.0,
            "mean_pvalue": 1.0,
            "max_pvalue": 1.0,
            "mean_abs_corr": 0.0,
        }

    pvals = []
    abs_corrs = []
    for e, m in aligned_pairs.tolist():
        x = np.asarray(routing_signature[:, int(e)], dtype=np.float64)
        y = np.asarray(reference_mixture[:, int(m)], dtype=np.float64)
        if x.size == 0 or y.size == 0 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
            pvals.append(1.0)
            abs_corrs.append(0.0)
            continue
        corr, pval = pearsonr(x, y)
        if corr is None or not np.isfinite(corr):
            corr = 0.0
        if pval is None or not np.isfinite(pval):
            pval = 1.0
        pvals.append(float(pval))
        abs_corrs.append(float(abs(corr)))

    pvals = np.asarray(pvals, dtype=np.float64)
    abs_corrs = np.asarray(abs_corrs, dtype=np.float64)
    p_thr = 0.05
    c_thr = 0.3
    sig = (pvals < p_thr) & (abs_corrs >= c_thr)

    return {
        "corr_threshold": float(c_thr),
        "pvalue_threshold": float(p_thr),
        "significant_pair_count": int(np.sum(sig)),
        "significant_pair_rate": float(np.mean(sig)) if sig.size > 0 else 0.0,
        "mean_pvalue": float(np.mean(pvals)) if pvals.size > 0 else 1.0,
        "max_pvalue": float(np.max(pvals)) if pvals.size > 0 else 1.0,
        "mean_abs_corr": float(np.mean(abs_corrs)) if abs_corrs.size > 0 else 0.0,
    }


class CaseAEvaluator:
    def __init__(self, case_dir, logger=None):
        self.case_dir = case_dir
        self.logger = logger
        self.oracle_file = os.path.join(case_dir, "oracle_case_a_eval.npz")
        self.client_summary_file = os.path.join(case_dir, "case_a_client_summary.json")
        self.learned_file = os.path.join(case_dir, "learned_case_a_eval.npz")
        self.loaded = False
        self.oracle_mixture = None
        self.node_soft_mixture = None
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

        self.node_soft_mixture = None
        if os.path.isfile(self.client_summary_file):
            try:
                with open(self.client_summary_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                clients = payload.get("clients", [])
                mech_names = [str(x) for x in self.mechanism_names.tolist()]
                soft = np.zeros_like(self.oracle_mixture, dtype=np.float32)
                for item in clients:
                    cid = int(item.get("client_id", -1))
                    if cid < 0 or cid >= soft.shape[0]:
                        continue
                    ratio_map = item.get("node_soft_ratio", {})
                    vals = np.asarray(
                        [float(ratio_map.get(name, 0.0)) for name in mech_names],
                        dtype=np.float32,
                    )
                    vals = np.clip(vals, 0.0, None)
                    s = float(vals.sum())
                    if s <= 1e-12:
                        vals = np.ones_like(vals, dtype=np.float32) / float(
                            max(1, vals.size)
                        )
                    else:
                        vals = vals / s
                    soft[cid] = vals
                self.node_soft_mixture = soft
            except Exception:
                self.node_soft_mixture = None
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
            return 0.0, 0.0, np.zeros((0, num_mechanisms), dtype=np.int64), []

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
            return cluster_purity, 0.0, contingency, []

        ridx, cidx = linear_sum_assignment(-contingency)
        matching_acc = float(
            contingency[ridx, cidx].sum() / max(int(contingency.sum()), 1)
        )
        mapping = [
            {"cluster_id": int(r), "mechanism_id": int(c)}
            for r, c in zip(ridx.tolist(), cidx.tolist())
        ]
        return cluster_purity, matching_acc, contingency, mapping

    def _write_human_readable_outputs(
        self,
        client_ids,
        routing_signature,
        oracle_subset,
        routing_metrics,
        slot_purity,
        slot_majority,
        contingency,
        cluster_mapping,
        observation_dashboard,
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
            header += [f"reference_{name}" for name in mechanism_names]
            header += [f"routing_expert_{i}" for i in range(num_experts)]
            header += ["reference_label", "routing_label"]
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
        usage_ratio = np.mean(routing_signature, axis=0).astype(np.float32)
        support_threshold = 1.0 / max(1, num_experts)
        support_clients = np.sum(routing_signature >= support_threshold, axis=0).astype(
            np.int64
        )
        for e in range(slot_purity.shape[0]):
            major = int(slot_majority[e])
            slot_readable.append(
                {
                    "expert_id": int(e),
                    "purity": float(slot_purity[e]),
                    "usage_ratio": float(usage_ratio[e]),
                    "supporting_clients": int(support_clients[e]),
                    "majority_mechanism_id": major,
                    "majority_mechanism_name": (
                        mechanism_names[major]
                        if 0 <= major < len(mechanism_names)
                        else "unknown"
                    ),
                }
            )

        redundant_pairs = []
        if routing_signature.shape[0] > 1 and routing_signature.shape[1] > 1:
            corr_mat = np.corrcoef(routing_signature.T)
            if np.ndim(corr_mat) == 2:
                for i in range(corr_mat.shape[0]):
                    for j in range(i + 1, corr_mat.shape[1]):
                        corr_ij = float(corr_mat[i, j])
                        if np.isfinite(corr_ij) and corr_ij >= 0.8:
                            redundant_pairs.append(
                                {
                                    "expert_i": int(i),
                                    "expert_j": int(j),
                                    "corr": corr_ij,
                                }
                            )

        expert_diagnostics = {
            "avg_purity": float(np.mean(slot_purity)) if slot_purity.size > 0 else 0.0,
            "avg_usage": float(np.mean(usage_ratio)) if usage_ratio.size > 0 else 0.0,
            "support_threshold": float(support_threshold),
            "redundant_pairs": redundant_pairs,
        }

        summary = {
            "case": "A",
            "npz": "learned_case_a_eval.npz",
            "metrics": {k: float(v) for k, v in metrics.items()},
            "observation_dashboard": observation_dashboard,
            "aligned_pairs_signed": aligned_pairs_readable,
            "cluster_to_mechanism_mapping": cluster_mapping,
            "expert_slot": slot_readable,
            "expert_diagnostics": expert_diagnostics,
            "files": {
                "routing_vs_reference_csv": os.path.basename(routing_csv),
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
        node_soft_subset = (
            None
            if self.node_soft_mixture is None
            else self.node_soft_mixture[client_ids].astype(np.float32)
        )
        recalc_node_soft_subset = None
        if all("node_soft_recalc_target" in u for u in uploads):
            recalc_list = []
            for u in uploads:
                t = u.get("node_soft_recalc_target")
                if t is None:
                    recalc_list = []
                    break
                if hasattr(t, "numpy"):
                    t_np = t.numpy()
                else:
                    t_np = np.asarray(t, dtype=np.float32)
                recalc_list.append(np.asarray(t_np, dtype=np.float32).reshape(-1))

            if len(recalc_list) == len(uploads):
                max_dim = max(arr.shape[0] for arr in recalc_list)
                stacked = np.zeros((len(recalc_list), max_dim), dtype=np.float32)
                for i, arr in enumerate(recalc_list):
                    use = min(max_dim, arr.shape[0])
                    stacked[i, :use] = arr[:use]
                if stacked.shape[1] > oracle_subset.shape[1]:
                    stacked = stacked[:, : oracle_subset.shape[1]]
                elif stacked.shape[1] < oracle_subset.shape[1]:
                    pad = np.zeros(
                        (stacked.shape[0], oracle_subset.shape[1] - stacked.shape[1]),
                        dtype=np.float32,
                    )
                    stacked = np.concatenate([stacked, pad], axis=1)
                stacked = np.clip(stacked, 0.0, None)
                stacked = stacked / np.maximum(stacked.sum(axis=1, keepdims=True), 1e-8)
                recalc_node_soft_subset = stacked.astype(np.float32)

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
        cluster_purity, matching_acc, contingency, cluster_mapping = (
            self._cluster_matching_metrics(
                bank_members,
                oracle_label_by_cid,
                num_mechanisms=oracle_subset.shape[1],
            )
        )

        node_soft_metrics = None
        node_soft_slot_purity = None
        node_soft_slot_majority = None
        node_soft_cluster_purity = 0.0
        node_soft_cluster_matching_acc = 0.0
        node_soft_cluster_mapping = []
        node_soft_contingency = np.zeros_like(contingency)
        if node_soft_subset is not None:
            node_soft_metrics = self._routing_oracle_metrics(
                routing_signature, node_soft_subset
            )
            node_soft_slot_purity, node_soft_slot_majority = self._expert_slot_purity(
                routing_signature, node_soft_metrics["oracle_label"]
            )
            node_soft_label_by_cid = {
                int(cid): int(lb)
                for cid, lb in zip(
                    client_ids.tolist(), node_soft_metrics["oracle_label"].tolist()
                )
            }
            (
                node_soft_cluster_purity,
                node_soft_cluster_matching_acc,
                node_soft_contingency,
                node_soft_cluster_mapping,
            ) = self._cluster_matching_metrics(
                bank_members,
                node_soft_label_by_cid,
                num_mechanisms=node_soft_subset.shape[1],
            )

        recalc_metrics = None
        recalc_slot_purity = None
        recalc_slot_majority = None
        recalc_cluster_purity = 0.0
        recalc_cluster_matching_acc = 0.0
        recalc_cluster_mapping = []
        recalc_contingency = np.zeros_like(contingency)
        if recalc_node_soft_subset is not None:
            recalc_metrics = self._routing_oracle_metrics(
                routing_signature, recalc_node_soft_subset
            )
            recalc_slot_purity, recalc_slot_majority = self._expert_slot_purity(
                routing_signature, recalc_metrics["oracle_label"]
            )
            recalc_label_by_cid = {
                int(cid): int(lb)
                for cid, lb in zip(
                    client_ids.tolist(), recalc_metrics["oracle_label"].tolist()
                )
            }
            (
                recalc_cluster_purity,
                recalc_cluster_matching_acc,
                recalc_contingency,
                recalc_cluster_mapping,
            ) = self._cluster_matching_metrics(
                bank_members,
                recalc_label_by_cid,
                num_mechanisms=recalc_node_soft_subset.shape[1],
            )

        if node_soft_metrics is not None:
            primary_reference_name = "node_soft_mixture"
            primary_metrics = node_soft_metrics
            primary_slot_purity = node_soft_slot_purity
            primary_slot_majority = node_soft_slot_majority
            primary_cluster_purity = node_soft_cluster_purity
            primary_cluster_matching_acc = node_soft_cluster_matching_acc
            primary_contingency = node_soft_contingency
            primary_cluster_mapping = node_soft_cluster_mapping
            primary_subset = node_soft_subset
        else:
            primary_reference_name = "oracle_mixture"
            primary_metrics = routing_metrics
            primary_slot_purity = slot_purity
            primary_slot_majority = slot_majority
            primary_cluster_purity = cluster_purity
            primary_cluster_matching_acc = matching_acc
            primary_contingency = contingency
            primary_cluster_mapping = cluster_mapping
            primary_subset = oracle_subset

        signed_pairs = primary_metrics["aligned_pairs_signed"]
        if signed_pairs.size > 0:
            signed_vals = np.asarray(
                [
                    primary_metrics["pearson_matrix"][int(e), int(m)]
                    for e, m in signed_pairs.tolist()
                ],
                dtype=np.float32,
            )
        else:
            signed_vals = np.asarray([], dtype=np.float32)
        strong_corr_threshold = 0.5
        strong_pair_count = int(np.sum(np.abs(signed_vals) >= strong_corr_threshold))
        primary_sig = _aligned_pair_significance(
            routing_signature,
            primary_subset,
            primary_metrics["aligned_pairs_signed"],
        )
        oracle_sig = _aligned_pair_significance(
            routing_signature,
            oracle_subset,
            routing_metrics["aligned_pairs_signed"],
        )

        o1_pass = bool(
            (float(primary_metrics["aligned_abs_pearson"]) >= 0.5)
            and (int(strong_pair_count) >= 2)
        )
        o2_pass = bool(
            (float(primary_metrics["aligned_abs_pearson"]) >= 0.4)
            and (float(primary_metrics["routing_aligned_acc_signed"]) >= 0.4)
            and (float(primary_sig["significant_pair_rate"]) >= 0.5)
        )
        o3_pass = bool(
            (float(primary_cluster_purity) >= 0.8)
            and (float(primary_cluster_matching_acc) >= 0.45)
        )
        pass_count = int(o1_pass) + int(o2_pass) + int(o3_pass)
        if pass_count == 3:
            support_level = "strong_support"
        elif pass_count == 2:
            support_level = "partial_support"
        elif pass_count == 1:
            support_level = "weak_support"
        else:
            support_level = "not_supported"

        observation_status = {
            "o1_pass": bool(o1_pass),
            "o2_pass": bool(o2_pass),
            "o3_pass": bool(o3_pass),
            "pass_count": int(pass_count),
            "support_level": support_level,
        }

        observation_dashboard = {
            "primary_reference": primary_reference_name,
            "o1_expert_mechanism_correspondence": {
                "aligned_signed_pearson": float(
                    primary_metrics["aligned_signed_pearson"]
                ),
                "strong_pair_corr_threshold": float(strong_corr_threshold),
                "strong_pair_count": int(strong_pair_count),
                "num_aligned_pairs": int(signed_pairs.shape[0]),
            },
            "o2_routing_reference_correlation": {
                "routing_aligned_acc": float(
                    primary_metrics["routing_aligned_acc_signed"]
                ),
                "aligned_abs_pearson": float(primary_metrics["aligned_abs_pearson"]),
                "positive_pair_ratio": float(primary_metrics["positive_pair_ratio"]),
            },
            "o2_significance": primary_sig,
            "o3_server_matching_quality": {
                "cluster_purity": float(primary_cluster_purity),
                "cluster_matching_acc": float(primary_cluster_matching_acc),
                "cluster_to_mechanism_mapping": primary_cluster_mapping,
            },
            "status": observation_status,
        }
        if node_soft_metrics is not None:
            dominant_oracle = np.argmax(oracle_subset, axis=1).astype(np.int64)
            dominant_soft = np.argmax(node_soft_subset, axis=1).astype(np.int64)
            soft_oracle_dom_match = float(np.mean(dominant_oracle == dominant_soft))
            observation_dashboard["reference_consistency"] = {
                "dominant_match_rate_node_soft_vs_oracle": soft_oracle_dom_match
            }
            observation_dashboard["design_reference_oracle"] = {
                "o1_expert_mechanism_correspondence": {
                    "aligned_signed_pearson": float(
                        routing_metrics["aligned_signed_pearson"]
                    ),
                    "strong_pair_corr_threshold": float(strong_corr_threshold),
                    "strong_pair_count": int(
                        np.sum(
                            np.abs(
                                np.asarray(
                                    [
                                        routing_metrics["pearson_matrix"][
                                            int(e), int(m)
                                        ]
                                        for e, m in routing_metrics[
                                            "aligned_pairs_signed"
                                        ].tolist()
                                    ],
                                    dtype=np.float32,
                                )
                            )
                            >= strong_corr_threshold
                        )
                    ),
                    "num_aligned_pairs": int(
                        routing_metrics["aligned_pairs_signed"].shape[0]
                    ),
                },
                "o2_routing_target_oracle_correlation": {
                    "routing_aligned_acc": float(
                        routing_metrics["routing_aligned_acc_signed"]
                    ),
                    "aligned_abs_pearson": float(
                        routing_metrics["aligned_abs_pearson"]
                    ),
                    "positive_pair_ratio": float(
                        routing_metrics["positive_pair_ratio"]
                    ),
                },
                "o2_significance": oracle_sig,
                "o3_server_matching_quality": {
                    "cluster_purity": float(cluster_purity),
                    "cluster_matching_acc": float(matching_acc),
                    "cluster_to_mechanism_mapping": cluster_mapping,
                },
            }

        if recalc_metrics is not None:
            recalc_sig = _aligned_pair_significance(
                routing_signature,
                recalc_node_soft_subset,
                recalc_metrics["aligned_pairs_signed"],
            )
            observation_dashboard["secondary_reference_subgraph_recalc_node_soft"] = {
                "o1_expert_mechanism_correspondence": {
                    "aligned_signed_pearson": float(
                        recalc_metrics["aligned_signed_pearson"]
                    ),
                    "strong_pair_corr_threshold": float(strong_corr_threshold),
                    "strong_pair_count": int(
                        np.sum(
                            np.abs(
                                np.asarray(
                                    [
                                        recalc_metrics["pearson_matrix"][int(e), int(m)]
                                        for e, m in recalc_metrics[
                                            "aligned_pairs_signed"
                                        ].tolist()
                                    ],
                                    dtype=np.float32,
                                )
                            )
                            >= strong_corr_threshold
                        )
                    ),
                    "num_aligned_pairs": int(
                        recalc_metrics["aligned_pairs_signed"].shape[0]
                    ),
                },
                "o2_routing_recalc_node_soft_correlation": {
                    "routing_aligned_acc": float(
                        recalc_metrics["routing_aligned_acc_signed"]
                    ),
                    "aligned_abs_pearson": float(recalc_metrics["aligned_abs_pearson"]),
                    "positive_pair_ratio": float(recalc_metrics["positive_pair_ratio"]),
                },
                "o2_significance": recalc_sig,
                "o3_server_matching_quality": {
                    "cluster_purity": float(recalc_cluster_purity),
                    "cluster_matching_acc": float(recalc_cluster_matching_acc),
                    "cluster_to_mechanism_mapping": recalc_cluster_mapping,
                },
            }

            if node_soft_subset is not None:
                dom_soft = np.argmax(node_soft_subset, axis=1).astype(np.int64)
                dom_recalc = np.argmax(recalc_node_soft_subset, axis=1).astype(np.int64)
                observation_dashboard.setdefault("reference_consistency", {})[
                    "dominant_match_rate_node_soft_vs_recalc_node_soft"
                ] = float(np.mean(dom_soft == dom_recalc))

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
            node_soft_mixture=(
                node_soft_subset
                if node_soft_subset is not None
                else np.zeros_like(oracle_subset, dtype=np.float32)
            ),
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
            node_soft_routing_aligned_acc=np.asarray(
                [
                    (
                        0.0
                        if node_soft_metrics is None
                        else node_soft_metrics["routing_aligned_acc_signed"]
                    )
                ],
                dtype=np.float32,
            ),
            node_soft_aligned_abs_pearson=np.asarray(
                [
                    (
                        0.0
                        if node_soft_metrics is None
                        else node_soft_metrics["aligned_abs_pearson"]
                    )
                ],
                dtype=np.float32,
            ),
            node_soft_aligned_signed_pearson=np.asarray(
                [
                    (
                        0.0
                        if node_soft_metrics is None
                        else node_soft_metrics["aligned_signed_pearson"]
                    )
                ],
                dtype=np.float32,
            ),
            node_soft_cluster_purity=np.asarray(
                [node_soft_cluster_purity], dtype=np.float32
            ),
            node_soft_cluster_matching_acc=np.asarray(
                [node_soft_cluster_matching_acc], dtype=np.float32
            ),
            node_soft_cluster_contingency=node_soft_contingency.astype(np.int64),
            recalc_node_soft_routing_aligned_acc=np.asarray(
                [
                    (
                        0.0
                        if recalc_metrics is None
                        else recalc_metrics["routing_aligned_acc_signed"]
                    )
                ],
                dtype=np.float32,
            ),
            recalc_node_soft_aligned_abs_pearson=np.asarray(
                [
                    (
                        0.0
                        if recalc_metrics is None
                        else recalc_metrics["aligned_abs_pearson"]
                    )
                ],
                dtype=np.float32,
            ),
            recalc_node_soft_aligned_signed_pearson=np.asarray(
                [
                    (
                        0.0
                        if recalc_metrics is None
                        else recalc_metrics["aligned_signed_pearson"]
                    )
                ],
                dtype=np.float32,
            ),
            recalc_node_soft_cluster_purity=np.asarray(
                [recalc_cluster_purity], dtype=np.float32
            ),
            recalc_node_soft_cluster_matching_acc=np.asarray(
                [recalc_cluster_matching_acc], dtype=np.float32
            ),
            recalc_node_soft_cluster_contingency=recalc_contingency.astype(np.int64),
            bank_prototypes=(
                bank_prototypes
                if bank_prototypes is not None
                else np.zeros((0, 0), dtype=np.float32)
            ),
        )

        metrics = {
            "routing_aligned_acc": primary_metrics["routing_aligned_acc_signed"],
            "routing_aligned_acc_abs": primary_metrics["routing_aligned_acc_abs"],
            "routing_ari": primary_metrics["routing_ari"],
            "routing_nmi": primary_metrics["routing_nmi"],
            "aligned_abs_pearson": primary_metrics["aligned_abs_pearson"],
            "aligned_abs_spearman": primary_metrics["aligned_abs_spearman"],
            "aligned_signed_pearson": primary_metrics["aligned_signed_pearson"],
            "aligned_signed_spearman": primary_metrics["aligned_signed_spearman"],
            "positive_pair_ratio": primary_metrics["positive_pair_ratio"],
            "negative_pair_ratio": primary_metrics["negative_pair_ratio"],
            "cluster_purity": primary_cluster_purity,
            "cluster_matching_acc": primary_cluster_matching_acc,
            "o1_pass": 1.0 if o1_pass else 0.0,
            "o2_pass": 1.0 if o2_pass else 0.0,
            "o3_pass": 1.0 if o3_pass else 0.0,
            "o2_significant_pair_rate": float(primary_sig["significant_pair_rate"]),
            "target_oracle_routing_aligned_acc": routing_metrics[
                "routing_aligned_acc_signed"
            ],
            "target_oracle_aligned_abs_pearson": routing_metrics["aligned_abs_pearson"],
            "target_oracle_aligned_signed_pearson": routing_metrics[
                "aligned_signed_pearson"
            ],
            "target_oracle_cluster_purity": cluster_purity,
            "target_oracle_cluster_matching_acc": matching_acc,
            "target_oracle_o2_significant_pair_rate": float(
                oracle_sig["significant_pair_rate"]
            ),
        }
        if node_soft_metrics is not None:
            metrics["node_soft_routing_aligned_acc"] = node_soft_metrics[
                "routing_aligned_acc_signed"
            ]
            metrics["node_soft_aligned_abs_pearson"] = node_soft_metrics[
                "aligned_abs_pearson"
            ]
            metrics["node_soft_aligned_signed_pearson"] = node_soft_metrics[
                "aligned_signed_pearson"
            ]
            metrics["node_soft_cluster_purity"] = node_soft_cluster_purity
            metrics["node_soft_cluster_matching_acc"] = node_soft_cluster_matching_acc

        if recalc_metrics is not None:
            metrics["recalc_node_soft_routing_aligned_acc"] = recalc_metrics[
                "routing_aligned_acc_signed"
            ]
            metrics["recalc_node_soft_aligned_abs_pearson"] = recalc_metrics[
                "aligned_abs_pearson"
            ]
            metrics["recalc_node_soft_aligned_signed_pearson"] = recalc_metrics[
                "aligned_signed_pearson"
            ]
            metrics["recalc_node_soft_cluster_purity"] = recalc_cluster_purity
            metrics["recalc_node_soft_cluster_matching_acc"] = (
                recalc_cluster_matching_acc
            )

        full_payload = {
            "primary_reference": primary_reference_name,
            "routing_signature": routing_signature.tolist(),
            "oracle_mixture": oracle_subset.tolist(),
            "node_soft_mixture": (
                None if node_soft_subset is None else node_soft_subset.tolist()
            ),
            "recalc_node_soft_mixture": (
                None
                if recalc_node_soft_subset is None
                else recalc_node_soft_subset.tolist()
            ),
            "reference_mixture": primary_subset.tolist(),
            "primary_pearson_matrix": primary_metrics["pearson_matrix"].tolist(),
            "primary_spearman_matrix": primary_metrics["spearman_matrix"].tolist(),
            "pearson_matrix": routing_metrics["pearson_matrix"].tolist(),
            "spearman_matrix": routing_metrics["spearman_matrix"].tolist(),
            "aligned_pairs_abs": routing_metrics["aligned_pairs_abs"].tolist(),
            "aligned_pairs_signed": routing_metrics["aligned_pairs_signed"].tolist(),
            "routing_label": routing_metrics["routing_label"].tolist(),
            "oracle_label": routing_metrics["oracle_label"].tolist(),
            "expert_slot_purity": slot_purity.tolist(),
            "expert_slot_majority": slot_majority.tolist(),
            "primary_expert_slot_purity": primary_slot_purity.tolist(),
            "primary_expert_slot_majority": primary_slot_majority.tolist(),
            "cluster_contingency": contingency.tolist(),
            "cluster_to_mechanism_mapping": cluster_mapping,
            "primary_cluster_contingency": primary_contingency.tolist(),
            "primary_cluster_to_mechanism_mapping": primary_cluster_mapping,
            "node_soft_cluster_contingency": node_soft_contingency.tolist(),
            "node_soft_cluster_to_mechanism_mapping": node_soft_cluster_mapping,
            "recalc_node_soft_cluster_contingency": recalc_contingency.tolist(),
            "recalc_node_soft_cluster_to_mechanism_mapping": recalc_cluster_mapping,
            "cluster_purity": float(cluster_purity),
            "cluster_matching_acc": float(matching_acc),
            "observation_dashboard": observation_dashboard,
            "observation_status": observation_status,
            "metrics": {k: float(v) for k, v in metrics.items()},
        }

        human_outputs = self._write_human_readable_outputs(
            client_ids=client_ids,
            routing_signature=routing_signature,
            oracle_subset=primary_subset,
            routing_metrics=primary_metrics,
            slot_purity=primary_slot_purity,
            slot_majority=primary_slot_majority,
            contingency=primary_contingency,
            cluster_mapping=primary_cluster_mapping,
            observation_dashboard=observation_dashboard,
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

import csv
import json
import math
import os

import numpy as np


def _safe_float(value, default=0.0):
    try:
        out = float(value)
    except Exception:
        return float(default)
    if not np.isfinite(out):
        return float(default)
    return float(out)


def _cosine_similarity(a, b, eps=1e-8):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= eps or nb <= eps:
        return 0.0
    return float(np.dot(a, b) / max(na * nb, eps))


def _state_dict_to_vector(state_dict):
    parts = []
    for name in sorted(state_dict.keys()):
        val = state_dict[name]
        if hasattr(val, "detach"):
            arr = val.detach().cpu().numpy()
        else:
            arr = np.asarray(val)
        parts.append(np.asarray(arr, dtype=np.float32).reshape(-1))
    if len(parts) == 0:
        return np.zeros((1,), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def _build_param_signature(upload):
    exp_states = upload.get("expert_states", None)
    routing_sig = upload.get("routing_signature", None)
    if exp_states is None or routing_sig is None or len(exp_states) == 0:
        return None

    if hasattr(routing_sig, "detach"):
        weights = routing_sig.detach().cpu().numpy().astype(np.float32).reshape(-1)
    else:
        weights = np.asarray(routing_sig, dtype=np.float32).reshape(-1)

    exp_vecs = [_state_dict_to_vector(s) for s in exp_states]
    m = min(len(exp_vecs), int(weights.shape[0]))
    if m <= 0:
        return None

    exp_vecs = exp_vecs[:m]
    weights = weights[:m]
    weights = np.clip(weights, 0.0, None)
    denom = float(np.sum(weights))
    if denom <= 1e-8:
        weights = np.ones_like(weights, dtype=np.float32) / float(m)
    else:
        weights = weights / denom

    # Weighted expert-parameter centroid. This is more stable than per-index
    # comparison and remains meaningful when expert roles softly mix.
    signature = np.zeros_like(exp_vecs[0], dtype=np.float32)
    for w, v in zip(weights.tolist(), exp_vecs):
        signature += float(w) * v
    return signature


class CaseBEvaluator:
    def __init__(self, case_dir, logger=None, tail_ratio=0.2):
        self.case_dir = case_dir
        self.logger = logger
        self.tail_ratio = float(np.clip(tail_ratio, 0.05, 0.5))

        self.family_file = os.path.join(case_dir, "case_b_client_family.json")
        self.meta_file = os.path.join(case_dir, "metadata.json")

        self.loaded = False
        self.family_by_client = {}
        self.tail_clients = set()
        self.heterogeneity_by_client = {}

    def _metadata_case_type(self):
        if not os.path.isfile(self.meta_file):
            return ""
        try:
            with open(self.meta_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            return ""
        return str(payload.get("case", "")).strip().lower()

    def is_ready(self):
        if self.case_dir is None:
            return False
        if os.path.isfile(self.family_file):
            return True
        return self._metadata_case_type() == "b"

    def _load_config(self):
        if self.loaded:
            return

        family_by_client = {}
        tail_clients = set()
        heterogeneity = {}

        if os.path.isfile(self.family_file):
            try:
                with open(self.family_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                payload = {}

            if isinstance(payload.get("family_by_client"), dict):
                for k, v in payload["family_by_client"].items():
                    cid = int(k)
                    family_by_client[cid] = str(v)

            if isinstance(payload.get("tail_clients"), list):
                for cid in payload["tail_clients"]:
                    tail_clients.add(int(cid))

            if isinstance(payload.get("heterogeneity_by_client"), dict):
                for k, v in payload["heterogeneity_by_client"].items():
                    heterogeneity[int(k)] = _safe_float(v, default=0.0)

            if isinstance(payload.get("clients"), list):
                for item in payload["clients"]:
                    if not isinstance(item, dict):
                        continue
                    cid = int(item.get("client_id", -1))
                    if cid < 0:
                        continue
                    if "family" in item:
                        family_by_client[cid] = str(item.get("family"))
                    if bool(item.get("is_tail", False)):
                        tail_clients.add(cid)
                    if "heterogeneity" in item:
                        heterogeneity[cid] = _safe_float(item.get("heterogeneity"))

        self.family_by_client = family_by_client
        self.tail_clients = tail_clients
        self.heterogeneity_by_client = heterogeneity
        self.loaded = True

    def _cluster_family_purity(self, cluster_member_meta, family_lookup):
        if not cluster_member_meta:
            return 0.0, []

        details = []
        total = 0
        weighted_major = 0
        for cluster_id, members in enumerate(cluster_member_meta):
            counts = {}
            for member in members:
                cid = int(member.get("client_id", -1))
                if cid not in family_lookup:
                    continue
                fam = str(family_lookup[cid])
                counts[fam] = counts.get(fam, 0) + 1
            size = int(sum(counts.values()))
            if size <= 0:
                continue
            major_family = max(counts, key=counts.get)
            major_count = int(counts[major_family])
            purity = float(major_count / max(size, 1))
            details.append(
                {
                    "cluster_id": int(cluster_id),
                    "size": size,
                    "major_family": str(major_family),
                    "major_count": major_count,
                    "purity": purity,
                    "family_count_map": counts,
                }
            )
            total += size
            weighted_major += major_count

        weighted_purity = float(weighted_major / max(total, 1))
        return weighted_purity, details

    def evaluate_and_export(self, client_reports, uploads, bank):
        if not self.is_ready() or len(uploads) == 0:
            return None
        self._load_config()

        upload_by_cid = {}
        for u in uploads:
            cid = int(u.get("client_id", -1))
            if cid < 0:
                continue
            upload_by_cid[cid] = u

        report_by_cid = {}
        for r in client_reports:
            cid = int(r.get("client_id", -1))
            if cid < 0:
                continue
            report_by_cid[cid] = r

        cids = sorted(set(upload_by_cid.keys()) | set(report_by_cid.keys()))
        if len(cids) == 0:
            return None

        routing_list = []
        acc_list = []
        private_usage_list = []
        loss_list = []

        for cid in cids:
            if cid in upload_by_cid:
                routing = upload_by_cid[cid]["routing_signature"].numpy().astype(np.float32)
            else:
                routing = np.zeros_like(routing_list[0]) if routing_list else np.zeros((1,), dtype=np.float32)
            routing_list.append(routing)

            report = report_by_cid.get(cid, {})
            acc_list.append(_safe_float(report.get("acc", 0.0), 0.0))
            loss_list.append(_safe_float(report.get("loss", 0.0), 0.0))
            private_usage_list.append(_safe_float(report.get("private_usage", 0.0), 0.0))

        routing_mat = np.stack(routing_list, axis=0).astype(np.float32)
        num_clients = int(routing_mat.shape[0])
        num_experts = int(routing_mat.shape[1])

        # Normalize defensively.
        routing_mat = np.clip(routing_mat, 0.0, None)
        routing_mat = routing_mat / np.maximum(routing_mat.sum(axis=1, keepdims=True), 1e-8)

        acc_arr = np.asarray(acc_list, dtype=np.float32)
        loss_arr = np.asarray(loss_list, dtype=np.float32)
        private_arr = np.asarray(private_usage_list, dtype=np.float32)

        dominant_expert = np.argmax(routing_mat, axis=1).astype(np.int64)
        dominant_weight = np.max(routing_mat, axis=1).astype(np.float32)
        routing_entropy = (
            -np.sum(routing_mat * np.log(np.maximum(routing_mat, 1e-8)), axis=1)
            / max(math.log(max(num_experts, 2)), 1e-8)
        ).astype(np.float32)

        family_lookup = {}
        for idx, cid in enumerate(cids):
            if cid in self.family_by_client:
                family_lookup[cid] = str(self.family_by_client[cid])
            else:
                family_lookup[cid] = "expert_" + str(int(dominant_expert[idx]))

        declared_tail = {cid for cid in self.tail_clients if cid in set(cids)}
        if len(declared_tail) > 0:
            tail_set = declared_tail
        else:
            k = max(1, int(math.ceil(self.tail_ratio * num_clients)))
            order = np.argsort(acc_arr)
            tail_set = {int(cids[i]) for i in order[:k].tolist()}
        head_set = {cid for cid in cids if cid not in tail_set}

        tail_mask = np.asarray([cid in tail_set for cid in cids], dtype=bool)
        head_mask = np.asarray([cid in head_set for cid in cids], dtype=bool)

        # Pairwise reuse metrics.
        same_family_cos = []
        diff_family_cos = []
        same_family_cos_routing = []
        diff_family_cos_routing = []
        same_family_dom = []
        diff_family_dom = []

        param_signature = {}
        for cid in cids:
            if cid in upload_by_cid:
                sig = _build_param_signature(upload_by_cid[cid])
                if sig is not None:
                    param_signature[int(cid)] = sig

        for i in range(num_clients):
            for j in range(i + 1, num_clients):
                sim_routing = _cosine_similarity(routing_mat[i], routing_mat[j])
                cid_i = int(cids[i])
                cid_j = int(cids[j])
                if cid_i in param_signature and cid_j in param_signature:
                    sim = _cosine_similarity(param_signature[cid_i], param_signature[cid_j])
                else:
                    sim = sim_routing
                same_dom = float(int(dominant_expert[i] == dominant_expert[j]))
                fi = family_lookup[cid_i]
                fj = family_lookup[cid_j]
                if fi == fj:
                    same_family_cos.append(sim)
                    same_family_cos_routing.append(sim_routing)
                    same_family_dom.append(same_dom)
                else:
                    diff_family_cos.append(sim)
                    diff_family_cos_routing.append(sim_routing)
                    diff_family_dom.append(same_dom)

        same_family_cos_mean = float(np.mean(same_family_cos)) if same_family_cos else 0.0
        diff_family_cos_mean = float(np.mean(diff_family_cos)) if diff_family_cos else 0.0
        same_family_cos_mean_routing = (
            float(np.mean(same_family_cos_routing)) if same_family_cos_routing else 0.0
        )
        diff_family_cos_mean_routing = (
            float(np.mean(diff_family_cos_routing)) if diff_family_cos_routing else 0.0
        )
        same_family_dom_mean = float(np.mean(same_family_dom)) if same_family_dom else 0.0
        diff_family_dom_mean = float(np.mean(diff_family_dom)) if diff_family_dom else 0.0

        hetero_scores = np.asarray(
            [self.heterogeneity_by_client.get(int(cid), np.nan) for cid in cids],
            dtype=np.float32,
        )
        hetero_private_corr = 0.0
        valid = np.isfinite(hetero_scores)
        if np.sum(valid) >= 3:
            x = hetero_scores[valid]
            y = private_arr[valid]
            if not (np.allclose(x, x[0]) or np.allclose(y, y[0])):
                hetero_private_corr = float(np.corrcoef(x, y)[0, 1])

        cluster_family_purity, cluster_family_detail = self._cluster_family_purity(
            getattr(bank, "cluster_member_meta", []), family_lookup
        )

        metrics = {
            "client_mean_acc": float(np.mean(acc_arr)),
            "client_worst_acc": float(np.min(acc_arr)),
            "client_p10_acc": float(np.percentile(acc_arr, 10)),
            "client_std_acc": float(np.std(acc_arr)),
            "client_mean_loss": float(np.mean(loss_arr)),
            "tail_ratio_used": float(len(tail_set) / max(num_clients, 1)),
            "tail_mean_acc": float(np.mean(acc_arr[tail_mask])) if np.any(tail_mask) else 0.0,
            "head_mean_acc": float(np.mean(acc_arr[head_mask])) if np.any(head_mask) else 0.0,
            "tail_mean_private_usage": float(np.mean(private_arr[tail_mask])) if np.any(tail_mask) else 0.0,
            "head_mean_private_usage": float(np.mean(private_arr[head_mask])) if np.any(head_mask) else 0.0,
            "overall_mean_private_usage": float(np.mean(private_arr)),
            "routing_entropy_mean": float(np.mean(routing_entropy)),
            "routing_entropy_std": float(np.std(routing_entropy)),
            "dominant_weight_mean": float(np.mean(dominant_weight)),
            "same_family_cosine_mean": same_family_cos_mean,
            "diff_family_cosine_mean": diff_family_cos_mean,
            "family_reuse_gap_cosine": same_family_cos_mean - diff_family_cos_mean,
            "same_family_cosine_mean_routing": same_family_cos_mean_routing,
            "diff_family_cosine_mean_routing": diff_family_cos_mean_routing,
            "family_reuse_gap_cosine_routing": (
                same_family_cos_mean_routing - diff_family_cos_mean_routing
            ),
            "same_family_dominant_match": same_family_dom_mean,
            "diff_family_dominant_match": diff_family_dom_mean,
            "family_reuse_gap_dominant": same_family_dom_mean - diff_family_dom_mean,
            "heterogeneity_private_corr": hetero_private_corr,
            "cluster_family_purity": cluster_family_purity,
        }

        client_rows = []
        for i, cid in enumerate(cids):
            row = {
                "client_id": int(cid),
                "family": str(family_lookup[int(cid)]),
                "is_tail": bool(int(cid) in tail_set),
                "acc": float(acc_arr[i]),
                "loss": float(loss_arr[i]),
                "private_usage": float(private_arr[i]),
                "routing_entropy": float(routing_entropy[i]),
                "dominant_expert": int(dominant_expert[i]),
                "dominant_weight": float(dominant_weight[i]),
            }
            for e in range(num_experts):
                row[f"routing_e{e}"] = float(routing_mat[i, e])
            client_rows.append(row)

        summary_path = os.path.join(self.case_dir, "learned_case_b_eval_summary.json")
        full_path = os.path.join(self.case_dir, "learned_case_b_eval_full.json")
        client_csv = os.path.join(self.case_dir, "learned_case_b_client_metrics.csv")
        routing_csv = os.path.join(self.case_dir, "learned_case_b_routing_matrix.csv")

        with open(client_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            header = [
                "client_id",
                "family",
                "is_tail",
                "acc",
                "loss",
                "private_usage",
                "routing_entropy",
                "dominant_expert",
                "dominant_weight",
            ] + [f"routing_e{e}" for e in range(num_experts)]
            writer.writerow(header)
            for row in client_rows:
                writer.writerow([row[h] for h in header])

        with open(routing_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            header = ["client_id", "family"] + [f"e{e}" for e in range(num_experts)]
            writer.writerow(header)
            for i, cid in enumerate(cids):
                writer.writerow(
                    [int(cid), str(family_lookup[int(cid)])]
                    + [float(v) for v in routing_mat[i].tolist()]
                )

        summary_payload = {
            "case": "B",
            "metrics": {k: float(v) for k, v in metrics.items()},
            "num_clients": num_clients,
            "num_experts": num_experts,
            "tail_clients": sorted([int(x) for x in tail_set]),
            "cluster_family_detail": cluster_family_detail,
            "files": {
                "client_metrics_csv": os.path.basename(client_csv),
                "routing_matrix_csv": os.path.basename(routing_csv),
                "full_json": os.path.basename(full_path),
            },
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, ensure_ascii=False, indent=2)

        full_payload = {
            "case": "B",
            "client_ids": [int(x) for x in cids],
            "family_by_client": {str(cid): family_lookup[int(cid)] for cid in cids},
            "tail_clients": sorted([int(x) for x in tail_set]),
            "routing_matrix": routing_mat.tolist(),
            "client_acc": acc_arr.tolist(),
            "client_loss": loss_arr.tolist(),
            "private_usage": private_arr.tolist(),
            "routing_entropy": routing_entropy.tolist(),
            "dominant_expert": dominant_expert.tolist(),
            "dominant_weight": dominant_weight.tolist(),
            "cluster_family_detail": cluster_family_detail,
            "metrics": {k: float(v) for k, v in metrics.items()},
        }
        with open(full_path, "w", encoding="utf-8") as f:
            json.dump(full_payload, f, ensure_ascii=False, indent=2)

        if self.logger is not None:
            self.logger.write_message(
                "case_b_eval client_mean_acc : "
                + format(metrics["client_mean_acc"], ".4f")
            )
            self.logger.write_message(
                "case_b_eval client_worst_acc : "
                + format(metrics["client_worst_acc"], ".4f")
            )
            self.logger.write_message(
                "case_b_eval tail_mean_acc : "
                + format(metrics["tail_mean_acc"], ".4f")
            )
            self.logger.write_message(
                "case_b_eval family_reuse_gap_cosine : "
                + format(metrics["family_reuse_gap_cosine"], ".4f")
            )
            self.logger.write_message(
                "case_b_eval cluster_family_purity : "
                + format(metrics["cluster_family_purity"], ".4f")
            )

        result = dict(metrics)
        result["case_matrices"] = full_payload
        return result

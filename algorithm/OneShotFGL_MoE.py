import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithm.Base import BaseClient, BaseServer
from utils.case_eval_b import CaseBEvaluator


# 安全取参数快照
def _clone_state_dict(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


# 加权平均状态字典  用于聚合专家状态和路由器状态  以权重的形式输入多个状态字典  输出一个加权平均后的状态
def _weighted_average_state_dict(state_items):
    if not state_items:
        return {}
    total_weight = sum(float(w) for w, _ in state_items)
    if total_weight <= 0:
        total_weight = float(len(state_items))
        state_items = [(1.0, s) for _, s in state_items]

    out_state = {}
    ref_state = state_items[0][1]
    for name in ref_state:
        acc = None
        for weight, state in state_items:
            piece = state[name].float() * (float(weight) / total_weight)
            acc = piece if acc is None else (acc + piece)
        out_state[name] = acc
    return out_state


def _cosine_similarity(a, b, eps=1e-8):
    denom = (a.norm(p=2) * b.norm(p=2)).clamp_min(eps)
    return float(torch.dot(a, b) / denom)


def _to_jsonable(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _dump_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, ensure_ascii=False, indent=2)


# One-shot FGL MoE的核心组件  包括轻量级专家  专家路由器  全局专家库  以及OneShotFGLMoEServer和OneShotFGLMoEClient的实现
# 这里是一个轻量专家模块
class LightweightExpert(nn.Module):
    """Lightweight delta head (low-rank adapter style)."""

    def __init__(self, in_dim, out_dim, rank, dropout):
        super(LightweightExpert, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        h = self.dropout(x)
        h = F.relu(self.down(h))
        return self.up(h) + self.bias


class ResidualPrivateExpert(nn.Module):
    """Smaller private residual expert used only on the client."""

    def __init__(self, in_dim, out_dim, rank, dropout):
        super(ResidualPrivateExpert, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        h = self.dropout(x)
        h = F.relu(self.down(h))
        return self.up(h) + self.bias


# 根据输入特征 输出每个专家的选择概率
# router 学的是“这个样本该交给哪些专家” prior 是从服务器专家库学到的全局偏好； temperature 越小，选择越“硬”。
class ExpertRouter(nn.Module):
    def __init__(self, in_dim, num_experts):
        super(ExpertRouter, self).__init__()
        self.fc = nn.Linear(in_dim, num_experts)

    def forward(self, x, prior=None, temperature=1.0):
        logits = self.fc(x) / max(float(temperature), 1e-4)
        if prior is not None:
            logits = logits + torch.log(prior.clamp_min(1e-8)).unsqueeze(0)
        probs = F.softmax(logits, dim=-1)
        return probs


# 全局专家库  用于聚合和存储从客户端上传的专家知识  包括专家原型 专家状态和路由器偏好
# 这里一个问题是它是将样本多、全局置信度高的客户端的路由权重更大
class GlobalExpertBank:
    def __init__(
        self,
        match_tau=0.75,
        max_bank_size=16,
        log_compress_sample_weight=True,
    ):
        self.match_tau = match_tau
        self.max_bank_size = max_bank_size
        self.log_compress_sample_weight = bool(log_compress_sample_weight)
        self.prototypes = None
        self.expert_states = []
        self.routing_prior = None
        self.cluster_member_meta = []

    def _pack_payload(self):
        if self.prototypes is None or len(self.expert_states) == 0:
            return None
        return {
            "bank_prototypes": self.prototypes.clone(),
            "bank_states": copy.deepcopy(self.expert_states),
            "routing_prior": (
                None if self.routing_prior is None else self.routing_prior.clone()
            ),
        }

    def export_payload(self):
        return self._pack_payload()

    def _collect_items(self, uploads):
        expert_items = []
        routing_items = []
        for upload in uploads:
            num_samples = float(upload["num_samples"])
            sample_scale = (
                float(np.log1p(max(num_samples, 0.0)))
                if self.log_compress_sample_weight
                else num_samples
            )
            global_conf = float(upload["global_confidence"])
            protos = upload["expert_prototypes"].float()
            exp_states = upload["expert_states"]
            exp_conf = upload["expert_confidence"].float()

            routing_items.append(
                (sample_scale * global_conf, upload["routing_signature"].float())
            )

            for expert_idx in range(protos.shape[0]):
                weight = (
                    sample_scale
                    * float(exp_conf[expert_idx].item())
                    * max(global_conf, 1e-4)
                )
                expert_items.append(
                    {
                        "weight": max(weight, 1e-6),
                        "prototype": protos[expert_idx],
                        "state": exp_states[expert_idx],
                        "client_id": int(upload.get("client_id", -1)),
                        "expert_idx": int(expert_idx),
                    }
                )
        return expert_items, routing_items

    def _finalize_routing_prior(self, routing_items):
        if len(routing_items) > 0:
            self.routing_prior = _weighted_average_state_dict(
                [(w, {"r": r}) for w, r in routing_items]
            )["r"]
            self.routing_prior = (
                self.routing_prior / self.routing_prior.sum().clamp_min(1e-8)
            )

    def _build_by_cluster(self, expert_items):
        clusters = []
        for item in expert_items:
            best_id = -1
            best_sim = -1.0
            for cid, cluster in enumerate(clusters):
                sim = _cosine_similarity(item["prototype"], cluster["prototype"])
                if sim > best_sim:
                    best_sim = sim
                    best_id = cid

            if best_id < 0 or best_sim < self.match_tau:
                clusters.append(
                    {
                        "total_weight": item["weight"],
                        "prototype": item["prototype"].clone(),
                        "state_items": [(item["weight"], item["state"])],
                        "members": [
                            {
                                "client_id": int(item["client_id"]),
                                "expert_idx": int(item["expert_idx"]),
                            }
                        ],
                    }
                )
                continue

            cluster = clusters[best_id]
            old_w = cluster["total_weight"]
            new_w = old_w + item["weight"]
            cluster["prototype"] = (
                cluster["prototype"] * old_w + item["prototype"] * item["weight"]
            ) / max(new_w, 1e-8)
            cluster["state_items"].append((item["weight"], item["state"]))
            cluster["total_weight"] = new_w
            cluster["members"].append(
                {
                    "client_id": int(item["client_id"]),
                    "expert_idx": int(item["expert_idx"]),
                }
            )

        clusters.sort(key=lambda x: x["total_weight"], reverse=True)
        clusters = clusters[: self.max_bank_size]
        if len(clusters) == 0:
            self.cluster_member_meta = []
            self.prototypes = None
            self.expert_states = []
            return

        self.prototypes = torch.stack([c["prototype"].cpu() for c in clusters], dim=0)
        self.expert_states = [
            _weighted_average_state_dict(c["state_items"]) for c in clusters
        ]
        self.cluster_member_meta = [copy.deepcopy(c["members"]) for c in clusters]

    def _build_by_aligned_index(self, expert_items):
        grouped = {}
        for item in expert_items:
            idx = int(item["expert_idx"])
            grouped.setdefault(idx, []).append(item)

        if len(grouped) == 0:
            self.cluster_member_meta = []
            self.prototypes = None
            self.expert_states = []
            return

        ordered_idx = sorted(grouped.keys())[: self.max_bank_size]
        prototypes = []
        states = []
        members = []
        for idx in ordered_idx:
            items = grouped[idx]
            if len(items) >= 3:
                # Keep consensus members only to avoid averaging in outlier experts.
                proto_stack = torch.stack([it["prototype"] for it in items], dim=0)
                weight_vec = torch.tensor(
                    [max(float(it["weight"]), 1e-6) for it in items], dtype=torch.float32
                )
                weight_vec = weight_vec / weight_vec.sum().clamp_min(1e-8)
                center = (proto_stack * weight_vec.unsqueeze(1)).sum(dim=0)
                center = F.normalize(center, p=2, dim=0)

                sim_vals = []
                for it in items:
                    sim_vals.append(_cosine_similarity(F.normalize(it["prototype"], p=2, dim=0), center))

                sim_np = np.asarray(sim_vals, dtype=np.float32)
                keep_count = max(2, int(np.ceil(0.67 * len(items))))
                keep_order = np.argsort(sim_np)[::-1][:keep_count]
                keep_set = {int(k) for k in keep_order.tolist()}
                items = [it for i, it in enumerate(items) if i in keep_set]

            total_w = float(sum(float(it["weight"]) for it in items))
            if total_w <= 1e-8:
                total_w = float(len(items))

            proto = None
            state_items = []
            member_list = []
            for it in items:
                w = float(it["weight"]) / total_w
                piece = it["prototype"] * w
                proto = piece if proto is None else (proto + piece)
                state_items.append((max(float(it["weight"]), 1e-6), it["state"]))
                member_list.append(
                    {
                        "client_id": int(it["client_id"]),
                        "expert_idx": int(it["expert_idx"]),
                    }
                )

            prototypes.append(proto.cpu())
            states.append(_weighted_average_state_dict(state_items))
            members.append(member_list)

        self.prototypes = torch.stack(prototypes, dim=0)
        self.expert_states = states
        self.cluster_member_meta = members

    def build(self, uploads):
        if len(uploads) == 0:
            self.cluster_member_meta = []
            return

        expert_items, routing_items = self._collect_items(uploads)
        self._build_by_aligned_index(expert_items)
        self._finalize_routing_prior(routing_items)


class OneShotFGLMoEServer(BaseServer):
    """
    Mixture of Relational Experts for one-shot FGL.
    """

    def __init__(self, args, clients, model, data, logger):
        super(OneShotFGLMoEServer, self).__init__(args, clients, model, data, logger)
        self.args = args
        self.device = torch.device(
            "cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu"
        )
        self.bank = GlobalExpertBank(
            match_tau=args.expert_match_tau,
            max_bank_size=args.global_bank_size,
            log_compress_sample_weight=(
                int(getattr(args, "bank_weight_log_compress", 1)) == 1
            ),
        )
        self.case_b_evaluator = None
        case_eval_dir = getattr(args, "case_eval_dir", None)
        trace_base = case_eval_dir if case_eval_dir is not None else args.logs_dir
        self.matrix_trace_dir = os.path.join(trace_base, "matrix_trace_json")
        self.trace_round = 0
        self._client_after_receive_cache = {}
        self._last_uploads = []
        self._pre_download_reports = {}
        self._post_download_reports = {}
        if case_eval_dir is not None:
            evaluator_b = CaseBEvaluator(
                case_eval_dir,
                logger=logger,
                tail_ratio=float(getattr(args, "case_b_tail_ratio", 0.2)),
            )
            if evaluator_b.is_ready():
                self.case_b_evaluator = evaluator_b

    def _compute_data_heterogeneity_by_client(self, client_ids):
        eps = 1e-8
        cids = [int(cid) for cid in client_ids]
        if len(cids) == 0:
            return {}

        num_classes = int(getattr(self.args, "num_classes", 0))
        if num_classes <= 0:
            num_classes = 1
            for cid in cids:
                y = self.clients[cid].data.y
                if y.numel() > 0:
                    num_classes = max(num_classes, int(y.max().item()) + 1)

        counts_by_client = {}
        global_counts = np.zeros((num_classes,), dtype=np.float64)
        for cid in cids:
            data = self.clients[cid].data
            if hasattr(data, "train_mask") and int(data.train_mask.sum().item()) > 0:
                y_np = data.y[data.train_mask].detach().cpu().numpy().astype(np.int64)
            else:
                y_np = data.y.detach().cpu().numpy().astype(np.int64)

            counts = np.bincount(y_np, minlength=num_classes).astype(np.float64)
            counts_by_client[cid] = counts
            global_counts += counts

        global_dist = (global_counts + eps) / (
            float(global_counts.sum()) + eps * float(num_classes)
        )

        hetero = {}
        for cid in cids:
            counts = counts_by_client[cid]
            p = (counts + eps) / (float(counts.sum()) + eps * float(num_classes))
            m = 0.5 * (p + global_dist)
            js = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(
                global_dist * np.log(global_dist / m)
            )
            hetero[cid] = float(js)
        return hetero

    def communicate(self):
        payload = self.bank.export_payload()
        self._client_after_receive_cache = {}
        for cid in self.sampled_clients:
            for client_param, server_param in zip(
                self.clients[cid].model.parameters(), self.model.parameters()
            ):
                client_param.data.copy_(server_param.data)
            self.clients[cid].load_global_bank(payload)
            self._client_after_receive_cache[cid] = self.clients[
                cid
            ].export_runtime_matrices(use_prior=True)

    def aggregate(self):
        self.trace_round += 1
        print("---------------------------")
        print("knowledge package integration...")
        self.logger.write_separator()
        self.logger.write_message("knowledge package integration...")

        # Evaluate local models right after local training and before receiving
        # the newly aggregated bank of this round.
        pre_download_reports = {}
        for cid in self.sampled_clients:
            eval_out = self.clients[cid].evaluate(split="test")
            if eval_out is None:
                continue
            pre_download_reports[int(cid)] = {
                "loss": float(eval_out["loss"]),
                "acc": float(eval_out["acc"]),
                "private_usage": float(eval_out.get("private_usage", 0.0)),
            }

        uploads = []
        local_stage = []
        encoder_state_items = []
        for cid in self.sampled_clients:
            package = self.clients[cid].export_knowledge_package()
            package["client_id"] = int(cid)
            uploads.append(package)

            runtime_snapshot = self.clients[cid].export_runtime_matrices(
                use_prior=False
            )

            local_stage.append(
                {
                    "client_id": int(cid),
                    "routing_signature": runtime_snapshot["routing_signature"],
                    "expert_prototypes": runtime_snapshot["expert_prototypes"],
                    "routing_prior": runtime_snapshot["routing_prior"],
                    "router_temperature": runtime_snapshot["router_temperature"],
                    "router_topk": runtime_snapshot["router_topk"],
                    "routing_prior_mix": runtime_snapshot["routing_prior_mix"],
                    "use_prior": runtime_snapshot["use_prior"],
                    "node_route_probs": runtime_snapshot["node_route_probs"],
                    "node_homophily": runtime_snapshot["node_homophily"],
                    "node_features": runtime_snapshot["node_features"],
                    "expert_node_correct": runtime_snapshot["expert_node_correct"],
                    "expert_node_confidence": runtime_snapshot[
                        "expert_node_confidence"
                    ],
                    "expert_confidence": package["expert_confidence"],
                    "global_confidence": package["global_confidence"],
                }
            )

            weight = float(package["num_samples"]) * float(package["global_confidence"])
            encoder_state_items.append((max(weight, 1e-6), package["encoder_state"]))

        self._last_uploads = uploads

        if len(encoder_state_items) > 0:
            avg_encoder = _weighted_average_state_dict(encoder_state_items)
            self.model.load_state_dict(avg_encoder, strict=False)

        self.bank.build(uploads)
        num_bank_experts = (
            0 if self.bank.prototypes is None else int(self.bank.prototypes.shape[0])
        )
        print("global expert bank size : " + str(num_bank_experts))
        self.logger.write_global_expert_bank_size(num_bank_experts)

        # Apply the freshly aggregated bank to clients within this round so we
        # can directly compare pre-download vs post-download behavior.
        payload_new = self.bank.export_payload()
        post_download_reports = {}
        download_debug_rows = []
        for cid in self.sampled_clients:
            debug_row = self.clients[cid].load_global_bank(payload_new)
            if isinstance(debug_row, dict):
                debug_row["client_id"] = int(cid)
                download_debug_rows.append(debug_row)
            eval_out = self.clients[cid].evaluate(split="test")
            if eval_out is None:
                continue
            post_download_reports[int(cid)] = {
                "loss": float(eval_out["loss"]),
                "acc": float(eval_out["acc"]),
                "private_usage": float(eval_out.get("private_usage", 0.0)),
            }

        if len(download_debug_rows) > 0:
            accepted_flags = [bool(r.get("accepted", True)) for r in download_debug_rows]
            accepted_ratio = float(np.mean(np.asarray(accepted_flags, dtype=np.float32)))
            mean_applied = float(
                np.mean(
                    np.asarray(
                        [float(r.get("applied_experts", 0.0)) for r in download_debug_rows],
                        dtype=np.float32,
                    )
                )
            )
            mean_best_sim = float(
                np.mean(
                    np.asarray(
                        [float(r.get("mean_best_sim", 0.0)) for r in download_debug_rows],
                        dtype=np.float32,
                    )
                )
            )
            print(
                "download_accept_ratio : " + format(accepted_ratio, ".4f")
                + " | download_applied_experts_mean : "
                + format(mean_applied, ".2f")
                + " | download_mean_best_sim : "
                + format(mean_best_sim, ".4f")
            )
            self.logger.write_message(
                "download_accept_ratio : " + format(accepted_ratio, ".4f")
                + " | download_applied_experts_mean : "
                + format(mean_applied, ".2f")
                + " | download_mean_best_sim : "
                + format(mean_best_sim, ".4f")
            )

        self._pre_download_reports = pre_download_reports
        self._post_download_reports = post_download_reports

        shared_ids = sorted(
            set(pre_download_reports.keys()) & set(post_download_reports.keys())
        )
        if len(shared_ids) > 0:
            delta_acc = np.asarray(
                [
                    post_download_reports[cid]["acc"] - pre_download_reports[cid]["acc"]
                    for cid in shared_ids
                ],
                dtype=np.float32,
            )
            print("post_download_delta_acc_mean : " + format(float(delta_acc.mean()), ".4f"))
            self.logger.write_message(
                "post_download_delta_acc_mean : " + format(float(delta_acc.mean()), ".4f")
            )

            hetero_map = self._compute_data_heterogeneity_by_client(shared_ids)

            hetero_ids = [cid for cid in shared_ids if cid in hetero_map]
            if len(hetero_ids) > 0:
                hetero_scores = np.asarray([hetero_map[cid] for cid in hetero_ids], dtype=np.float32)
                threshold = float(np.median(hetero_scores))
                hard_ids = [cid for cid in hetero_ids if hetero_map[cid] >= threshold]
                if len(hard_ids) > 0:
                    hard_delta = np.asarray(
                        [
                            post_download_reports[cid]["acc"] - pre_download_reports[cid]["acc"]
                            for cid in hard_ids
                        ],
                        dtype=np.float32,
                    )
                    print(
                        "post_download_delta_acc_mean_heterogeneous : "
                        + format(float(hard_delta.mean()), ".4f")
                    )
                    self.logger.write_message(
                        "post_download_delta_acc_mean_heterogeneous : "
                        + format(float(hard_delta.mean()), ".4f")
                    )

            compare_payload = {
                "round": int(self.trace_round),
                "pre_download": pre_download_reports,
                "post_download": post_download_reports,
                "delta_acc_by_client": {
                    str(cid): float(
                        post_download_reports[cid]["acc"] - pre_download_reports[cid]["acc"]
                    )
                    for cid in shared_ids
                },
                "heterogeneity_by_client": {
                    str(cid): float(hetero_map[cid])
                    for cid in shared_ids
                    if cid in hetero_map
                },
                "heterogeneity_definition": "label_distribution_js_to_global_train_distribution",
            }
            _dump_json(
                os.path.join(
                    self.matrix_trace_dir,
                    f"pre_post_download_eval_round_{self.trace_round:03d}.json",
                ),
                compare_payload,
            )

        after_receive_stage = []
        for cid in self.sampled_clients:
            if cid in self._client_after_receive_cache:
                after_receive_stage.append(
                    {
                        "client_id": int(cid),
                        "snapshot": self._client_after_receive_cache[cid],
                    }
                )

        server_stage = {
            "global_expert_bank_size": int(num_bank_experts),
            "bank_prototypes": (
                None if self.bank.prototypes is None else self.bank.prototypes
            ),
            "routing_prior": (
                None if self.bank.routing_prior is None else self.bank.routing_prior
            ),
            "cluster_member_meta": self.bank.cluster_member_meta,
        }

        round_tag = f"round_{self.trace_round:03d}"
        _dump_json(
            os.path.join(self.matrix_trace_dir, f"client_local_{round_tag}.json"),
            {
                "stage": "client_local_after_train",
                "round": self.trace_round,
                "clients": local_stage,
            },
        )
        _dump_json(
            os.path.join(self.matrix_trace_dir, f"server_{round_tag}.json"),
            {
                "stage": "server_after_aggregate",
                "round": self.trace_round,
                "server": server_stage,
            },
        )
        _dump_json(
            os.path.join(
                self.matrix_trace_dir, f"client_after_receive_{round_tag}.json"
            ),
            {
                "stage": "client_after_receive_before_local_train",
                "round": self.trace_round,
                "clients": after_receive_stage,
            },
        )
        self.logger.write_message("case_b_eval matrix_trace_dir : " + self.matrix_trace_dir)

    def global_evaluate(self):
        client_losses = []
        client_accs = []
        client_reports = []
        for cid, client in enumerate(self.clients):
            result = client.evaluate(split="test")
            if result is None:
                continue
            client_losses.append(result["loss"])
            client_accs.append(result["acc"])
            result_with_id = dict(result)
            result_with_id["client_id"] = int(cid)
            client_reports.append(result_with_id)

        if len(client_accs) == 0:
            return super(OneShotFGLMoEServer, self).global_evaluate()

        mean_loss = float(sum(client_losses) / len(client_losses))
        mean_acc = float(sum(client_accs) / len(client_accs))
        worst_acc = float(min(client_accs))
        mean_private_usage = float(
            np.mean([float(r.get("private_usage", 0.0)) for r in client_reports])
        )

        print("client_mean_test_loss : " + format(mean_loss, ".4f"))
        print("client_mean_test_acc : " + format(mean_acc, ".4f"))
        print("client_worst_test_acc : " + format(worst_acc, ".4f"))
        print("client_mean_private_usage : " + format(mean_private_usage, ".4f"))

        self.logger.write_client_mean_test_loss(mean_loss)
        self.logger.write_client_mean_test_acc(mean_acc)
        self.logger.write_client_worst_test_acc(worst_acc)
        self.logger.write_message(
            "client_mean_private_usage : " + format(mean_private_usage, ".4f")
        )

        if self.case_b_evaluator is not None:
            metrics_b = self.case_b_evaluator.evaluate_and_export(
                client_reports=client_reports,
                uploads=self._last_uploads,
                bank=self.bank,
            )
            if metrics_b is not None:
                print(
                    "case_b_eval tail_mean_acc : "
                    + format(metrics_b["tail_mean_acc"], ".4f")
                )
                print(
                    "case_b_eval tail_mean_private_usage : "
                    + format(metrics_b["tail_mean_private_usage"], ".4f")
                )
                print(
                    "case_b_eval family_reuse_gap_cosine : "
                    + format(metrics_b["family_reuse_gap_cosine"], ".4f")
                )
                print(
                    "case_b_eval cluster_family_purity : "
                    + format(metrics_b["cluster_family_purity"], ".4f")
                )


class OneShotFGLMoEClient(BaseClient):
    def __init__(self, args, model, data):
        super(OneShotFGLMoEClient, self).__init__(args, model, data)
        self.args = args
        self.device = torch.device(
            "cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu"
        )

        self.num_classes = args.num_classes
        self.num_shared_experts = args.num_shared_experts
        self.private_weight = args.private_residual_weight
        self.router_temperature_init = float(args.router_temperature)
        self.router_temperature_final = float(
            getattr(args, "router_temperature_final", args.router_temperature)
        )
        if int(getattr(args, "num_rounds", 1)) == 1:
            self.router_temperature_final = max(
                self.router_temperature_final,
                float(getattr(args, "router_temperature_min_oneshot", 0.2)),
            )
        self.router_temperature_schedule = str(
            getattr(args, "router_temperature_schedule", "linear")
        ).lower()
        self.router_topk = int(max(0, getattr(args, "router_topk", 0)))
        if int(getattr(args, "num_rounds", 1)) == 1 and self.router_topk == 1:
            self.router_topk = 2
        self.router_topk_warmup_ratio = float(
            np.clip(getattr(args, "router_topk_warmup_ratio", 0.3), 0.0, 1.0)
        )
        self.oneshot_curriculum_enabled = (
            int(getattr(args, "oneshot_curriculum_enabled", 1)) == 1
        )
        self.routing_prior_mix_start = float(
            getattr(args, "routing_prior_mix_start", 0.0)
        )
        self.routing_prior_mix_end = float(
            getattr(args, "routing_prior_mix_end", args.routing_prior_mix)
        )
        self.bank_blend = args.bank_blend
        self.bank_blend_high = float(getattr(args, "bank_blend_high", 0.3))
        self.bank_sim_threshold_low = float(
            getattr(args, "bank_sim_threshold_low", 0.5)
        )
        self.bank_sim_threshold_high = float(
            getattr(args, "bank_sim_threshold_high", 0.8)
        )
        self.router_entropy_weight_base = float(args.router_entropy_weight)
        self.router_entropy_weight_late = float(
            getattr(args, "router_entropy_weight_late", args.router_entropy_weight)
        )
        self.router_balance_weight_base = float(args.router_balance_weight)
        self.router_balance_weight_late = float(
            getattr(args, "router_balance_weight_late", args.router_balance_weight)
        )
        self.router_schedule_warmup_ratio = float(
            np.clip(getattr(args, "router_schedule_warmup_ratio", 0.5), 0.0, 1.0)
        )
        self.expert_decorr_weight = float(getattr(args, "expert_decorr_weight", 0.02))
        self.expert_decorr_margin = float(getattr(args, "expert_decorr_margin", 0.2))
        self.router_supervision_weight = float(
            getattr(args, "router_supervision_weight", 0.2)
        )
        self.router_supervision_mode = str(
            getattr(args, "router_supervision_mode", "kl")
        ).lower()
        self.expert_anchor_weight = float(getattr(args, "expert_anchor_weight", 0.1))
        self.expert_semantic_temp = float(getattr(args, "expert_semantic_temp", 0.35))
        self.expert_semantic_sharpness = float(
            getattr(args, "expert_semantic_sharpness", 2.0)
        )
        self.semantic_contrast_strength = float(
            getattr(args, "semantic_contrast_strength", 0.6)
        )
        self.semantic_route_bias_init = float(
            getattr(args, "semantic_route_bias_init", 0.25)
        )
        self.semantic_route_bias_decay = float(
            getattr(args, "semantic_route_bias_decay", 1.0)
        )
        self.semantic_block_hard_ratio = float(
            np.clip(getattr(args, "semantic_block_hard_ratio", 0.5), 0.0, 1.0)
        )
        self.semantic_tail_boost = float(
            getattr(args, "semantic_tail_boost", 1.8)
        )
        self.expert_semantic_margin = float(getattr(args, "expert_semantic_margin", 0.05))
        self.expert_specialization_weight = float(getattr(args, "expert_specialization_weight", 0.7))
        self.expert_margin_weight = float(getattr(args, "expert_margin_weight", 0.03))
        self.expert_mutex_weight = float(getattr(args, "expert_mutex_weight", 0.02))
        self.expert_hsic_weight = float(getattr(args, "expert_hsic_weight", 0.02))
        self.private_expert_enabled = int(getattr(args, "private_expert_enabled", 1)) == 1
        self.private_gate_enabled = int(getattr(args, "private_gate_enabled", 1)) == 1
        self.private_gate_hidden = int(getattr(args, "private_gate_hidden", 8))
        self.private_gate_l1_weight = float(getattr(args, "private_gate_l1_weight", 5e-4))
        self.private_shared_warmup_ratio = float(
            np.clip(getattr(args, "private_shared_warmup_ratio", 0.7), 0.0, 0.95)
        )
        self.private_lr_multiplier = float(getattr(args, "private_lr_multiplier", 0.5))
        self.private_weight_decay_multiplier = float(
            getattr(args, "private_weight_decay_multiplier", 3.0)
        )
        self.private_expert_rank = int(getattr(args, "private_expert_rank", 8))
        self.local_step = 0
        self.total_local_steps = max(1, int(args.num_rounds) * int(args.T_L))
        self.cached_node_soft_matrix = None
        self.cached_node_soft_target = None

        hidden_dim = self._infer_hidden_dim()
        rank = min(args.expert_rank, hidden_dim)

        # Semantic-basis preset: first 4 pure semantics, remaining experts are mixtures.
        num_semantic_bases = 4
        semantic_gen = torch.Generator(device="cpu")
        semantic_gen.manual_seed(42)

        expert_coeffs = torch.zeros(
            (self.num_shared_experts, num_semantic_bases),
            dtype=torch.float32,
        )
        for i in range(min(self.num_shared_experts, num_semantic_bases)):
            expert_coeffs[i, i] = 1.0

        if self.num_shared_experts > num_semantic_bases:
            mixed_coeffs = torch.rand(
                (self.num_shared_experts - num_semantic_bases, num_semantic_bases),
                generator=semantic_gen,
                dtype=torch.float32,
            )
            mixed_coeffs = mixed_coeffs / mixed_coeffs.sum(dim=1, keepdim=True).clamp_min(1e-8)
            expert_coeffs[num_semantic_bases:] = mixed_coeffs

        with torch.no_grad():
            emb_for_semantic, _ = self.model(self.data)
            emb_for_semantic = emb_for_semantic.detach()

        num_nodes = int(emb_for_semantic.shape[0])
        y = self.data.y
        node_device = emb_for_semantic.device

        degree = torch.zeros(num_nodes, dtype=torch.float32, device=node_device)
        homophily = torch.full((num_nodes,), 0.5, dtype=torch.float32, device=node_device)
        if hasattr(self.data, "edge_index") and self.data.edge_index.numel() > 0:
            src = self.data.edge_index[0]
            dst = self.data.edge_index[1]
            same_label = (y[src] == y[dst]).float()
            degree.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
            homophily = torch.zeros(num_nodes, dtype=torch.float32, device=node_device)
            homophily.scatter_add_(0, src, same_label)
            homophily = homophily / degree.clamp_min(1.0)

        valid_hom = homophily
        q_low = torch.quantile(valid_hom, 0.3)
        q_high = torch.quantile(valid_hom, 0.7)

        community_mask = homophily >= q_high
        heterophily_mask = homophily <= q_low

        boundary_mask = (homophily >= 0.4) & (homophily <= 0.6)
        min_k = max(1, int(np.ceil(0.1 * num_nodes)))
        max_k = max(min_k, int(np.floor(0.4 * num_nodes)))
        b_count = int(boundary_mask.sum().item())
        if b_count < min_k or b_count > max_k:
            dev = torch.abs(homophily - 0.5)
            k = min(max_k, max(min_k, int(0.2 * num_nodes)))
            keep = torch.topk(dev, k=k, largest=False).indices
            boundary_mask = torch.zeros_like(boundary_mask)
            boundary_mask[keep] = True

        x_feat = self.data.x.detach().to(node_device).float()
        feat_center = x_feat.mean(dim=0, keepdim=True)
        feat_score = torch.norm(x_feat - feat_center, dim=1)
        k_feat = min(max_k, max(min_k, int(0.2 * num_nodes)))
        feat_idx = torch.topk(feat_score, k=k_feat, largest=True).indices
        feature_mask = torch.zeros((num_nodes,), dtype=torch.bool, device=node_device)
        feature_mask[feat_idx] = True

        semantic_masks = [community_mask, boundary_mask, heterophily_mask, feature_mask]

        train_mask_sem = self._get_mask(split="train")
        nmf_x = emb_for_semantic[train_mask_sem].detach().cpu().float().numpy()
        nmf_x = nmf_x - nmf_x.min(axis=0, keepdims=True) + 1e-6
        from sklearn.decomposition import NMF
        nmf_components = max(1, min(4, int(nmf_x.shape[0]), int(nmf_x.shape[1])))
        nmf = NMF(n_components=nmf_components, init="nndsvd", random_state=42, max_iter=500)
        nmf_w = nmf.fit_transform(nmf_x)
        base_projection = torch.tensor(nmf.components_, dtype=torch.float32)
        sem_signal = torch.stack(
            [community_mask.float(), boundary_mask.float(), heterophily_mask.float(), feature_mask.float()],
            dim=1,
        )[train_mask_sem].detach().cpu().float()
        nmf_w_t = torch.tensor(nmf_w, dtype=torch.float32)
        used = set()
        reorder = []
        for sem_idx in range(nmf_components):
            best_idx, best_score = -1, -1e9
            for comp_idx in range(nmf_components):
                if comp_idx in used:
                    continue
                s = F.cosine_similarity(sem_signal[:, sem_idx], nmf_w_t[:, comp_idx], dim=0).item()
                if s > best_score:
                    best_idx, best_score = comp_idx, s
            reorder.append(best_idx)
            used.add(best_idx)
        if len(reorder) > 0:
            base_projection = base_projection[reorder]
        nmf_all_x = emb_for_semantic.detach().cpu().float().numpy()
        nmf_all_x = nmf_all_x - nmf_x.min(axis=0, keepdims=True) + 1e-6
        nmf_node_soft = torch.tensor(nmf.transform(nmf_all_x), dtype=torch.float32)
        if len(reorder) > 0:
            nmf_node_soft = nmf_node_soft[:, reorder]
        if nmf_components < 4:
            pad_dim = 4 - nmf_components
            pad_basis = torch.randn((pad_dim, base_projection.shape[1]), generator=semantic_gen, dtype=torch.float32)
            pad_basis = F.normalize(pad_basis, p=2, dim=1)
            base_projection = torch.cat([base_projection, pad_basis], dim=0)
            pad_soft = torch.full((nmf_node_soft.shape[0], pad_dim), 1e-3, dtype=torch.float32)
            nmf_node_soft = torch.cat([nmf_node_soft, pad_soft], dim=1)
        nmf_node_soft = nmf_node_soft / nmf_node_soft.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.nmf_semantic_soft = nmf_node_soft.to(self.device)
        base_projection = F.normalize(base_projection, p=2, dim=1)
        ortho_rows = []
        for row in base_projection:
            vec = row.clone()
            for prev in ortho_rows:
                vec = vec - torch.dot(vec, prev) * prev
            vec = vec / vec.norm(p=2).clamp_min(1e-8)
            ortho_rows.append(vec)
        base_projection = torch.stack(ortho_rows, dim=0)
        if base_projection.shape[0] > 1 and self.semantic_contrast_strength > 0.0:
            contrast_rows = []
            row_sum = base_projection.sum(dim=0, keepdim=True)
            for idx in range(base_projection.shape[0]):
                others = (row_sum - base_projection[idx : idx + 1]) / max(
                    base_projection.shape[0] - 1, 1
                )
                vec = base_projection[idx] - self.semantic_contrast_strength * others.squeeze(0)
                vec = vec / vec.norm(p=2).clamp_min(1e-8)
                contrast_rows.append(vec)
            base_projection = torch.stack(contrast_rows, dim=0)
        ortho_rows = []
        for row in base_projection:
            vec = row.clone()
            for prev in ortho_rows:
                vec = vec - torch.dot(vec, prev) * prev
            vec = vec / vec.norm(p=2).clamp_min(1e-8)
            ortho_rows.append(vec)
        base_projection = torch.stack(ortho_rows, dim=0)
        basis_cos = torch.matmul(base_projection, base_projection.t()).detach().cpu().numpy()
        print("semantic_basis_cosine:\n" + np.array2string(basis_cos, precision=3))
        semantic_vectors = torch.matmul(expert_coeffs, base_projection)
        semantic_vectors = F.normalize(semantic_vectors, p=2, dim=1)
        self.semantic_anchors = semantic_vectors.clone().to(self.device)

        rank_profile = torch.linspace(0.5, 1.0, steps=rank, dtype=torch.float32).unsqueeze(1)

        self.shared_experts = nn.ModuleList()
        for expert_idx in range(self.num_shared_experts):
            expert = LightweightExpert(
                hidden_dim,
                self.num_classes,
                rank=rank,
                dropout=args.expert_dropout,
            ).to(self.device)
            with torch.no_grad():
                semantic_vec = semantic_vectors[expert_idx].to(self.device)
                down_init = rank_profile.to(self.device) * semantic_vec.unsqueeze(0)
                expert.down.weight.data.copy_(down_init * 0.01)
                nn.init.normal_(expert.up.weight, mean=0.0, std=0.01)
                expert.bias.data.zero_()
            self.shared_experts.append(expert)

        # Initialize first 4 experts with semantic-specific class priors so
        # expert ability is more aligned from the start.
        with torch.no_grad():
            init_train_mask = self._get_mask(split="train")
            y_all = self.data.y
            hom = torch.full(
                (emb_for_semantic.shape[0],),
                0.5,
                dtype=torch.float32,
                device=self.device,
            )
            if hasattr(self.data, "edge_index") and self.data.edge_index.numel() > 0:
                src = self.data.edge_index[0]
                dst = self.data.edge_index[1]
                same = (y_all[src] == y_all[dst]).float()
                deg = torch.zeros_like(hom)
                deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
                hom = torch.zeros_like(hom)
                hom.scatter_add_(0, src, same)
                hom = hom / deg.clamp_min(1.0)

            x0 = self.data.x.float().to(self.device)
            feat = torch.norm(x0 - x0.mean(dim=0, keepdim=True), dim=1)
            feat_z = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
            score = torch.stack(
                [
                    hom.clamp(0.0, 1.0),
                    (1.0 - 2.0 * torch.abs(hom - 0.5)).clamp(0.0, 1.0),
                    (1.0 - hom).clamp(0.0, 1.0),
                    feat_z.clamp(0.0, 1.0),
                ],
                dim=1,
            )
            soft4_init = F.softmax(score / 0.35, dim=1)

            for expert_idx in range(min(4, self.num_shared_experts)):
                w = soft4_init[:, expert_idx] * init_train_mask.float()
                if float(w.sum().item()) <= 1e-8:
                    continue
                cls_count = torch.zeros(
                    (self.num_classes,), dtype=torch.float32, device=self.device
                )
                cls_count.scatter_add_(0, y_all, w)
                cls_count = cls_count + 1.0
                prior = cls_count / cls_count.sum().clamp_min(1e-8)
                self.shared_experts[expert_idx].bias.data.copy_(torch.log(prior))

        if self.private_expert_enabled:
            private_rank = max(4, min(hidden_dim, int(self.private_expert_rank)))
            self.private_expert = ResidualPrivateExpert(
                hidden_dim,
                self.num_classes,
                rank=private_rank,
                dropout=min(0.5, float(args.expert_dropout) + 0.1),
            ).to(self.device)
            if self.private_gate_enabled:
                self.private_gate = nn.Sequential(
                    nn.Linear(3, self.private_gate_hidden),
                    nn.ReLU(),
                    nn.Linear(self.private_gate_hidden, 1),
                ).to(self.device)
            else:
                self.private_gate = None
        else:
            self.private_expert = None
            self.private_gate = None
        self.router = ExpertRouter(hidden_dim, self.num_shared_experts).to(self.device)
        if self.router.fc.weight.shape[0] >= 4:
            with torch.no_grad():
                self.router.fc.weight.data[:4].copy_(self.semantic_anchors[:4])
                self.router.fc.bias.data[:4].zero_()

        shared_expert_params = (
            list(self.shared_experts.parameters())
            + list(self.router.parameters())
        )
        private_expert_params = []
        if self.private_expert is not None:
            private_expert_params = list(self.private_expert.parameters())
        if self.private_gate is not None:
            private_expert_params += list(self.private_gate.parameters())

        self.shared_expert_optimizer = torch.optim.Adam(
            shared_expert_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        self.private_expert_optimizer = None
        if len(private_expert_params) > 0:
            self.private_expert_optimizer = torch.optim.Adam(
                private_expert_params,
                lr=args.learning_rate * max(self.private_lr_multiplier, 1e-4),
                weight_decay=args.weight_decay * max(self.private_weight_decay_multiplier, 1.0),
            )

        self.routing_prior = (
            torch.ones(self.num_shared_experts, device=self.device)
            / self.num_shared_experts
        )

        self.cached_node_soft_matrix, self.cached_node_soft_target = (
            self._infer_local_node_soft_reference()
        )

    def _infer_hidden_dim(self):
        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
        return int(emb.shape[-1])

    def _get_mask(self, split="train"):
        mask_name = split + "_mask"
        if hasattr(self.data, mask_name):
            mask = getattr(self.data, mask_name)
            if int(mask.sum().item()) > 0:
                return mask
        return torch.ones(len(self.data.y), dtype=torch.bool, device=self.data.y.device)

    def _align_target_dim(self, vec):
        vec = vec.view(-1)
        if vec.numel() <= 0:
            return None
        if vec.numel() > self.num_shared_experts:
            vec = vec[: self.num_shared_experts]
        elif vec.numel() < self.num_shared_experts:
            pad = torch.full(
                (self.num_shared_experts - vec.numel(),),
                1e-6,
                dtype=vec.dtype,
                device=vec.device,
            )
            vec = torch.cat([vec, pad], dim=0)
        vec = vec.clamp_min(0.0)
        return vec / vec.sum().clamp_min(1e-8)

    def _align_matrix_dim(self, mat):
        if mat is None or mat.ndim != 2 or mat.shape[0] <= 0:
            return None
        if mat.shape[1] > self.num_shared_experts:
            mat = mat[:, : self.num_shared_experts]
        elif mat.shape[1] < self.num_shared_experts:
            pad = torch.full(
                (mat.shape[0], self.num_shared_experts - mat.shape[1]),
                1e-6,
                dtype=mat.dtype,
                device=mat.device,
            )
            mat = torch.cat([mat, pad], dim=1)
        mat = mat.clamp_min(0.0)
        return mat / mat.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def _infer_local_node_soft_reference(self):
        matrix = None
        target = None

        if hasattr(self.data, "node_soft_matrix_recalc"):
            matrix = self.data.node_soft_matrix_recalc.detach().cpu().float()
        elif hasattr(self.data, "node_soft_matrix"):
            matrix = self.data.node_soft_matrix.detach().cpu().float()

        if hasattr(self.data, "node_soft_target_recalc"):
            target = self.data.node_soft_target_recalc.detach().cpu().float().view(-1)
        elif hasattr(self.data, "node_soft_target"):
            target = self.data.node_soft_target.detach().cpu().float().view(-1)
        elif matrix is not None:
            target = matrix.mean(dim=0)

        return matrix, target

    def _get_router_supervision(self, train_mask):
        matrix = self.cached_node_soft_matrix
        target = self.cached_node_soft_target

        out_matrix = None
        if (
            matrix is not None
            and matrix.ndim == 2
            and matrix.shape[0] == len(self.data.y)
        ):
            mat = matrix.to(self.device)
            if int(train_mask.sum().item()) > 0:
                target = mat[train_mask].mean(dim=0)
            else:
                target = mat.mean(dim=0)
            out_matrix = mat

        if target is None:
            return None, None

        target = self._align_target_dim(target.to(self.device).float())
        out_matrix = (
            self._align_matrix_dim(out_matrix) if out_matrix is not None else None
        )
        return target, out_matrix

    def _schedule_progress(self):
        if self.total_local_steps <= 1:
            return 1.0
        return float(
            np.clip(self.local_step / float(self.total_local_steps - 1), 0.0, 1.0)
        )

    def _current_temperature(self):
        init_t = float(max(1e-4, self.router_temperature_init))
        final_t = float(max(1e-4, self.router_temperature_final))
        mode = self.router_temperature_schedule
        p = self._schedule_progress()

        if mode == "none":
            return init_t
        if mode == "exp":
            ratio = final_t / max(init_t, 1e-8)
            return float(init_t * (ratio**p))
        return float(init_t + (final_t - init_t) * p)

    def _current_regularization_weights(self):
        warmup = float(self.router_schedule_warmup_ratio)
        p = self._schedule_progress()

        if p <= warmup:
            alpha = p / max(warmup, 1e-8)
            ent_w = self.router_entropy_weight_base * (0.5 + 0.5 * alpha)
            bal_w = self.router_balance_weight_base * (0.5 + 0.5 * alpha)
            return float(ent_w), float(bal_w)

        beta = (p - warmup) / max(1.0 - warmup, 1e-8)
        ent_w = (
            self.router_entropy_weight_base
            + (self.router_entropy_weight_late - self.router_entropy_weight_base) * beta
        )
        bal_w = (
            self.router_balance_weight_base
            + (self.router_balance_weight_late - self.router_balance_weight_base) * beta
        )
        return float(ent_w), float(bal_w)

    def _current_routing_prior_mix(self):
        if not self.oneshot_curriculum_enabled:
            return float(np.clip(self.routing_prior_mix_end, 0.0, 1.0))
        p = self._schedule_progress()
        mix = (
            self.routing_prior_mix_start
            + (self.routing_prior_mix_end - self.routing_prior_mix_start) * p
        )
        return float(np.clip(mix, 0.0, 1.0))

    def _current_topk(self):
        fixed_topk = min(int(self.router_topk), self.num_shared_experts)
        if fixed_topk <= 0:
            return 0
        if not self.oneshot_curriculum_enabled:
            return fixed_topk
        p = self._schedule_progress()
        if p < float(self.router_topk_warmup_ratio):
            return 0
        return fixed_topk

    def _current_private_phase(self):
        if not self.private_expert_enabled:
            return 0
        return 0 if self._schedule_progress() < self.private_shared_warmup_ratio else 1

    def _route(self, emb, use_prior=True, temperature=None):
        prior = None
        if use_prior:
            prior = self.routing_prior
        router_temp = (
            self._current_temperature() if temperature is None else temperature
        )
        probs = self.router(emb, prior=prior, temperature=router_temp)
        if use_prior:
            prior_mix = self._current_routing_prior_mix()
            probs = (
                1.0 - prior_mix
            ) * probs + prior_mix * self.routing_prior.unsqueeze(0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        topk = self._current_topk()
        if topk > 0 and topk < self.num_shared_experts:
            top_vals, top_idx = torch.topk(probs, k=topk, dim=1)
            masked = torch.zeros_like(probs)
            masked.scatter_(1, top_idx, top_vals)
            probs = masked / masked.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return probs

    def _shared_logits(self, emb, probs):
        expert_logits = [expert(emb) for expert in self.shared_experts]
        expert_logits = torch.stack(expert_logits, dim=1)
        shared_logits = (probs.unsqueeze(-1) * expert_logits).sum(dim=1)
        return shared_logits, expert_logits

    def _gate_features(self, shared_logits):
        shared_probs = F.softmax(shared_logits, dim=1)
        entropy = -torch.sum(
            shared_probs * torch.log(shared_probs.clamp_min(1e-8)), dim=1
        )
        entropy = entropy / max(np.log(max(self.num_classes, 2)), 1e-8)
        top2 = torch.topk(shared_probs, k=min(2, shared_probs.shape[1]), dim=1).values
        if top2.shape[1] == 1:
            margin = top2[:, 0]
        else:
            margin = top2[:, 0] - top2[:, 1]
        confidence_gap = 1.0 - top2[:, 0]
        return torch.stack([entropy, confidence_gap, 1.0 - margin], dim=1)

    def _private_gate_value(self, shared_logits):
        if self.private_gate is None:
            return None
        gate_input = self._gate_features(shared_logits.detach())
        gate = torch.sigmoid(self.private_gate(gate_input)).squeeze(-1)
        return gate

    # 对所有共享专家做embedding的预测  根据路由权重加权求和得到共享专家的输出  再和私有专家的输出按权重融合得到最终的logits
    def _moe_logits(self, emb, probs):
        shared_logits, expert_logits = self._shared_logits(emb, probs)
        if not self.private_expert_enabled:
            return shared_logits, expert_logits

        private_logits = self.private_expert(emb)
        if self.private_gate is not None:
            gate = self._private_gate_value(shared_logits)
            logits = shared_logits + gate.unsqueeze(-1) * self.private_weight * private_logits
        else:
            logits = shared_logits + self.private_weight * private_logits
        return logits, expert_logits

    def _estimate_private_usage(self, emb, mask=None):
        if not self.private_expert_enabled:
            return 0.0
        if mask is None:
            mask = torch.ones(
                emb.shape[0], dtype=torch.bool, device=emb.device
            )
        if int(mask.sum().item()) <= 0:
            return 0.0
        if self.private_gate is None:
            return float(self.private_weight)
        probs = self._route(emb, use_prior=False)
        shared_logits, _ = self._shared_logits(emb, probs)
        gate = self._private_gate_value(shared_logits[mask])
        return float(gate.mean().item())

    def train(self):
        # 1) Shared encoder update (keeps compatibility with original backbone optimization)
        base_loss = super(OneShotFGLMoEClient, self).train()
        # backbone的训练逻辑沿用原始框架

        # 2) MoE experts/router update
        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)

        emb = emb.detach()
        train_mask = self._get_mask(split="train")
        probs_prior = self._route(emb, use_prior=True)
        probs_flex = self._route(emb, use_prior=False)
        probs = 0.3 * probs_prior + 0.7 * probs_flex
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
        local_t = int(self.local_step % max(1, int(getattr(self.args, "T_L", 10))))
        if local_t < 3:
            focus_idx = 0
        elif local_t < 6:
            focus_idx = 1
        elif local_t < 8:
            focus_idx = 2
        else:
            focus_idx = -1
        for expert in self.shared_experts:
            for p in expert.parameters():
                p.requires_grad = True
        raw_x = self.data.x.float().to(self.device)
        if raw_x.shape[1] >= emb.shape[1]:
            raw_emb = raw_x[:, : emb.shape[1]]
        else:
            raw_emb = F.pad(raw_x, (0, emb.shape[1] - raw_x.shape[1]))
        hetero_emb = emb
        if hasattr(self.data, "edge_index") and self.data.edge_index.numel() > 0:
            src, dst = self.data.edge_index[0], self.data.edge_index[1]
            het_mask = (self.data.y[src] != self.data.y[dst])
            if int(het_mask.sum().item()) > 0:
                hs, hd = src[het_mask], dst[het_mask]
                agg = torch.zeros_like(emb)
                deg = torch.zeros((emb.shape[0],), dtype=emb.dtype, device=self.device)
                agg.scatter_add_(0, hs.unsqueeze(1).expand(-1, emb.shape[1]), emb[hd])
                deg.scatter_add_(0, hs, torch.ones_like(hs, dtype=emb.dtype))
                hetero_emb = torch.where(deg.unsqueeze(1) > 0, agg / deg.unsqueeze(1).clamp_min(1.0), emb)
        expert_inputs = [emb for _ in range(self.num_shared_experts)]
        if self.num_shared_experts >= 4:
            expert_inputs[0] = emb
            expert_inputs[1] = raw_emb - emb
            expert_inputs[2] = hetero_emb
            expert_inputs[3] = raw_emb
        for i in range(self.num_shared_experts):
            x_i = expert_inputs[i]
            x_i = x_i - x_i.mean(dim=0, keepdim=True)
            x_i = x_i / x_i.std(dim=0, keepdim=True).clamp_min(1e-4)
            expert_inputs[i] = x_i
        expert_logits = torch.stack([self.shared_experts[i](expert_inputs[i]) for i in range(self.num_shared_experts)], dim=1)
        uniform_probs = torch.full_like(probs, 1.0 / float(self.num_shared_experts))
        if focus_idx >= 0 and focus_idx < self.num_shared_experts:
            focus_probs = torch.zeros_like(probs)
            focus_probs[:, focus_idx] = 1.0
            probs_train = 0.4 * probs + 0.3 * uniform_probs + 0.3 * focus_probs
        else:
            probs_train = 0.7 * probs + 0.3 * uniform_probs
        probs_train = probs_train / probs_train.sum(dim=1, keepdim=True).clamp_min(1e-8)
        shared_logits = (probs_train.unsqueeze(-1) * expert_logits).sum(dim=1)

        expert_grad_scale = torch.full(
            (self.num_shared_experts,), 1.0, dtype=emb.dtype, device=self.device
        )
        if focus_idx >= 0 and focus_idx < self.num_shared_experts:
            expert_grad_scale = expert_grad_scale * 0.1
            expert_grad_scale[focus_idx] = 1.0

        loss_semantic_spec = torch.tensor(0.0, device=self.device)
        loss_hsic = torch.tensor(0.0, device=self.device)
        semantic_target = None
        if False and probs.shape[1] >= 4 and int(train_mask.sum().item()) > 0:
            if hasattr(self.data, "node_homophily") and self.data.node_homophily.shape[0] == emb.shape[0]:
                hom = self.data.node_homophily.to(self.device).float()
            else:
                hom = torch.full((emb.shape[0],), 0.5, dtype=torch.float32, device=self.device)
                if hasattr(self.data, "edge_index") and self.data.edge_index.numel() > 0:
                    src, dst = self.data.edge_index[0], self.data.edge_index[1]
                    same = (self.data.y[src] == self.data.y[dst]).float()
                    deg = torch.zeros_like(hom)
                    deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
                    hom = torch.zeros_like(hom)
                    hom.scatter_add_(0, src, same)
                    hom = hom / deg.clamp_min(1.0)
            x = self.data.x.float().to(self.device)
            feat = torch.norm(x - x.mean(dim=0, keepdim=True), dim=1)
            feat_z = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
            score = torch.stack([
                hom.clamp(0.0, 1.0),
                (1.0 - 2.0 * torch.abs(hom - 0.5)).clamp(0.0, 1.0),
                (1.0 - hom).clamp(0.0, 1.0),
                feat_z.clamp(0.0, 1.0),
            ], dim=1)
            score = (score - score.mean(dim=0, keepdim=True)) / score.std(dim=0, keepdim=True).clamp_min(1e-4)
            score = torch.sigmoid(score)
            score = score / score.mean(dim=0, keepdim=True).clamp_min(1e-4)
            soft4 = F.softmax(score / max(self.expert_semantic_temp, 1e-3), dim=1)
            if hasattr(self, "nmf_semantic_soft") and self.nmf_semantic_soft.shape[0] == soft4.shape[0]:
                soft4 = 0.45 * self.nmf_semantic_soft[:, :4] + 0.55 * soft4
            soft4 = soft4.pow(max(self.expert_semantic_sharpness, 1.0))
            soft4 = soft4 / soft4.sum(dim=1, keepdim=True).clamp_min(1e-8)
            hard4 = torch.zeros_like(soft4)
            hard4.scatter_(1, torch.argmax(soft4, dim=1, keepdim=True), 1.0)
            soft4 = self.semantic_block_hard_ratio * hard4 + (1.0 - self.semantic_block_hard_ratio) * soft4
            soft4 = soft4 / soft4.sum(dim=1, keepdim=True).clamp_min(1e-8)

            semantic_bias = self.semantic_route_bias_init * ((1.0 - self._schedule_progress()) ** self.semantic_route_bias_decay)
            if semantic_bias > 1e-8:
                bias = torch.zeros_like(probs)
                bias[:, :4] = soft4 - 0.25
                probs = probs * torch.exp(semantic_bias * bias)
                probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
                shared_logits = (probs.unsqueeze(-1) * expert_logits).sum(dim=1)

            semantic_target = torch.zeros_like(probs)
            semantic_target[:, :4] = soft4
            semantic_target = semantic_target / semantic_target.sum(dim=1, keepdim=True).clamp_min(1e-8)
            grad_mask = 0.9 * hard4 + 0.1 * soft4
            grad_mask[:, 1] = grad_mask[:, 1] * (self.semantic_tail_boost * 1.2)
            grad_mask[:, 3] = grad_mask[:, 3] * self.semantic_tail_boost
            grad_mask[:, 0] = grad_mask[:, 0] * (1.0 + 0.8 * hard4[:, 0]) * (1.0 - 0.6 * (hard4[:, 1] + hard4[:, 3]))
            gated_probs = probs.clone()
            gated_probs[:, :4] = gated_probs[:, :4] * grad_mask
            gated_probs = gated_probs / gated_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
            shared_logits = (gated_probs.unsqueeze(-1) * expert_logits).sum(dim=1)

            train_soft4 = soft4[train_mask]
            train_y = self.data.y[train_mask]
            logp_all = F.log_softmax(expert_logits[train_mask], dim=2)
            train_nll = -logp_all.gather(
                2, train_y.view(-1, 1, 1).expand(-1, logp_all.shape[1], 1)
            ).squeeze(2)

            per_expert_sem_loss = []
            for expert_idx in range(min(4, self.num_shared_experts)):
                w = train_soft4[:, expert_idx]
                if float(w.sum().item()) <= 1e-8:
                    per_expert_sem_loss.append(None)
                    continue
                target_nll = train_nll[:, expert_idx]
                per_expert_sem_loss.append((w * target_nll).sum() / w.sum().clamp_min(1e-8))

            sem_weights = torch.tensor(
                [1.2, self.semantic_tail_boost * 1.2, 1.0, self.semantic_tail_boost],
                dtype=torch.float32,
                device=self.device,
            )
            rank_terms = []
            active_cnt = 0
            for expert_idx, target_loss in enumerate(per_expert_sem_loss):
                if target_loss is None:
                    continue
                active_cnt += 1
                loss_semantic_spec = loss_semantic_spec + sem_weights[expert_idx] * target_loss
                w = train_soft4[:, expert_idx]
                if float(w.sum().item()) <= 1e-8:
                    continue
                for other_idx, other_loss in enumerate(per_expert_sem_loss):
                    if other_loss is None or other_idx == expert_idx:
                        continue
                    other_nll = train_nll[:, other_idx]
                    rank_terms.append(
                        (w * F.relu(target_nll + self.expert_semantic_margin - other_nll)).sum()
                        / w.sum().clamp_min(1e-8)
                    )
            if active_cnt > 0:
                loss_semantic_spec = self.expert_specialization_weight * loss_semantic_spec / max(1, active_cnt)
            if len(rank_terms) > 0:
                loss_semantic_spec = loss_semantic_spec + self.expert_margin_weight * torch.stack(rank_terms).mean()
            w_comm = train_soft4[:, 0]
            w_bound = train_soft4[:, 1]
            cb_terms = []
            if float(w_comm.sum().item()) > 1e-8:
                cb_terms.append((w_comm * F.relu(train_nll[:, 0] + self.expert_semantic_margin - train_nll[:, 1])).sum() / w_comm.sum().clamp_min(1e-8))
            if float(w_bound.sum().item()) > 1e-8:
                cb_terms.append((w_bound * F.relu(train_nll[:, 1] + self.expert_semantic_margin - train_nll[:, 0])).sum() / w_bound.sum().clamp_min(1e-8))
                cb_terms.append((w_bound * F.relu(train_nll[:, 1] + self.expert_semantic_margin - train_nll[:, 3])).sum() / w_bound.sum().clamp_min(1e-8))
            if len(cb_terms) > 0:
                loss_semantic_spec = loss_semantic_spec + self.expert_margin_weight * torch.stack(cb_terms).mean()

            pred = torch.argmax(expert_logits[train_mask, :4, :], dim=2)
            correct = (pred == train_y.unsqueeze(1)).float()
            mutex_terms = []
            for sem_idx in range(min(4, self.num_shared_experts)):
                w = train_soft4[:, sem_idx]
                denom = w.sum().clamp_min(1e-8)
                if float(denom.item()) <= 1e-8:
                    continue
                target_acc = (w * correct[:, sem_idx]).sum() / denom
                for other_idx in range(min(4, self.num_shared_experts)):
                    if other_idx == sem_idx:
                        continue
                    other_acc = (w * correct[:, other_idx]).sum() / denom
                    mutex_terms.append(F.relu(other_acc - target_acc))
            if len(mutex_terms) > 0:
                loss_semantic_spec = loss_semantic_spec + self.expert_mutex_weight * torch.stack(mutex_terms).mean()
            if self.expert_hsic_weight > 0 and int(train_mask.sum().item()) > 2:
                train_prob = F.softmax(expert_logits[train_mask, :4, :], dim=2)
                n = int(train_prob.shape[0])
                h = torch.eye(n, device=self.device) - torch.ones((n, n), device=self.device) / float(n)
                hsic_terms = []
                for i in range(4):
                    xi = train_prob[:, i, :] - train_prob[:, i, :].mean(dim=0, keepdim=True)
                    ki = torch.matmul(xi, xi.t())
                    for j in range(i + 1, 4):
                        xj = train_prob[:, j, :] - train_prob[:, j, :].mean(dim=0, keepdim=True)
                        kj = torch.matmul(xj, xj.t())
                        hsic_terms.append(torch.trace(torch.matmul(torch.matmul(ki, h), torch.matmul(kj, h))) / max((n - 1) ** 2, 1))
                if len(hsic_terms) > 0:
                    loss_hsic = self.expert_hsic_weight * torch.stack(hsic_terms).mean()
        if not self.private_expert_enabled:
            self.shared_expert_optimizer.zero_grad()
            log_probs = F.log_softmax(shared_logits, dim=1)
            loss_cls = F.nll_loss(log_probs[train_mask], self.data.y[train_mask])
            ent_weight, bal_weight = self._current_regularization_weights()
            entropy = (
                -(probs[train_mask] * torch.log(probs[train_mask].clamp_min(1e-8)))
                .sum(dim=1)
                .mean()
            )
            expert_load = probs[train_mask].mean(dim=0)
            target = torch.ones_like(expert_load) / self.num_shared_experts
            balance = ((expert_load - target) ** 2).sum()

            router_target, mech_matrix = self._get_router_supervision(train_mask)
            if router_target is not None:
                route_mean = probs[train_mask].mean(dim=0).clamp_min(1e-8)
                log_route = torch.log(route_mean)
                if self.router_supervision_mode == "ce":
                    loss_route_sup = -(router_target * log_route).sum()
                else:
                    loss_route_sup = F.kl_div(
                        log_route, router_target, reduction="sum", log_target=False
                    )
            else:
                loss_route_sup = torch.tensor(0.0, device=self.device)

            loss_route_node = torch.tensor(0.0, device=self.device)
            if semantic_target is not None:
                node_w = float(getattr(self.args, "router_node_supervision_weight", 0.5 * self.router_supervision_weight))
                loss_route_node = node_w * F.kl_div(
                    torch.log(probs[train_mask].clamp_min(1e-8)),
                    semantic_target[train_mask],
                    reduction="batchmean",
                    log_target=False,
                )

            protos = self._compute_expert_prototypes(emb, probs, train_mask)
            protos = F.normalize(protos, p=2, dim=1)
            sim_mat = torch.matmul(protos, protos.t())
            eye = torch.eye(sim_mat.shape[0], device=sim_mat.device, dtype=torch.bool)
            off_diag = sim_mat[~eye]
            if off_diag.numel() > 0:
                loss_decorr = torch.relu(off_diag - self.expert_decorr_margin).mean()
            else:
                loss_decorr = torch.tensor(0.0, device=sim_mat.device)

            if mech_matrix is not None:
                mech_protos = self._compute_mechanism_prototypes(
                    emb, mech_matrix, train_mask
                )
                mech_protos = F.normalize(mech_protos, p=2, dim=1)
                k = min(protos.shape[0], mech_protos.shape[0])
                anchor_cos = F.cosine_similarity(protos[:k], mech_protos[:k], dim=1)
                loss_anchor = (1.0 - anchor_cos).mean()
            else:
                loss_anchor = torch.tensor(0.0, device=self.device)

            loss_shared = (
                loss_cls
                + ent_weight * entropy
                + bal_weight * balance
                + self.router_supervision_weight * loss_route_sup
                + loss_route_node
                + loss_semantic_spec
                + self.expert_anchor_weight * loss_anchor
                + self.expert_decorr_weight * loss_decorr
                + loss_hsic
            )
            loss_shared.backward()
            for idx, expert in enumerate(self.shared_experts):
                scale = float(expert_grad_scale[idx].item())
                for p in expert.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale)
            self.shared_expert_optimizer.step()
            self.local_step += 1
            return float(base_loss + loss_shared.item())

        phase = self._current_private_phase()

        entropy = (
            -(probs[train_mask] * torch.log(probs[train_mask].clamp_min(1e-8)))
            .sum(dim=1)
            .mean()
        )
        expert_load = probs[train_mask].mean(dim=0)
        target = torch.ones_like(expert_load) / self.num_shared_experts
        balance = ((expert_load - target) ** 2).sum()

        router_target, mech_matrix = self._get_router_supervision(train_mask)
        if router_target is not None:
            route_mean = probs[train_mask].mean(dim=0).clamp_min(1e-8)
            log_route = torch.log(route_mean)
            if self.router_supervision_mode == "ce":
                loss_route_sup = -(router_target * log_route).sum()
            else:
                loss_route_sup = F.kl_div(
                    log_route, router_target, reduction="sum", log_target=False
                )
        else:
            loss_route_sup = torch.tensor(0.0, device=self.device)

        loss_route_node = torch.tensor(0.0, device=self.device)
        if semantic_target is not None:
            node_w = float(getattr(self.args, "router_node_supervision_weight", 0.5 * self.router_supervision_weight))
            loss_route_node = node_w * F.kl_div(
                torch.log(probs[train_mask].clamp_min(1e-8)),
                semantic_target[train_mask],
                reduction="batchmean",
                log_target=False,
            )

        protos = self._compute_expert_prototypes(emb, probs, train_mask)
        protos = F.normalize(protos, p=2, dim=1)
        sim_mat = torch.matmul(protos, protos.t())
        eye = torch.eye(sim_mat.shape[0], device=sim_mat.device, dtype=torch.bool)
        off_diag = sim_mat[~eye]
        if off_diag.numel() > 0:
            loss_decorr = torch.relu(off_diag - self.expert_decorr_margin).mean()
        else:
            loss_decorr = torch.tensor(0.0, device=sim_mat.device)

        if mech_matrix is not None:
            mech_protos = self._compute_mechanism_prototypes(
                emb, mech_matrix, train_mask
            )
            mech_protos = F.normalize(mech_protos, p=2, dim=1)
            k = min(protos.shape[0], mech_protos.shape[0])
            anchor_cos = F.cosine_similarity(protos[:k], mech_protos[:k], dim=1)
            loss_anchor = (1.0 - anchor_cos).mean()
        else:
            loss_anchor = torch.tensor(0.0, device=self.device)

        ent_weight, bal_weight = self._current_regularization_weights()

        if phase == 0:
            self.shared_expert_optimizer.zero_grad()
            log_probs = F.log_softmax(shared_logits, dim=1)
            loss_cls = F.nll_loss(log_probs[train_mask], self.data.y[train_mask])
            loss_shared = (
                loss_cls
                + ent_weight * entropy
                + bal_weight * balance
                + self.router_supervision_weight * loss_route_sup
                + loss_route_node
                + loss_semantic_spec
                + self.expert_anchor_weight * loss_anchor
                + self.expert_decorr_weight * loss_decorr
                + loss_hsic
            )
            loss_shared.backward()
            for idx, expert in enumerate(self.shared_experts):
                scale = float(expert_grad_scale[idx].item())
                for p in expert.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale)
            self.shared_expert_optimizer.step()
            self.local_step += 1
            return float(base_loss + loss_shared.item())

        self.private_expert_optimizer.zero_grad()
        gate = self._private_gate_value(shared_logits)
        if gate is None:
            gate = torch.full(
                (shared_logits.shape[0],),
                float(self.private_weight),
                device=shared_logits.device,
                dtype=shared_logits.dtype,
            )
        private_logits = self.private_expert(emb)
        logits = shared_logits.detach() + gate.unsqueeze(-1) * self.private_weight * private_logits
        log_probs = F.log_softmax(logits, dim=1)
        loss_cls = F.nll_loss(log_probs[train_mask], self.data.y[train_mask])
        gate_l1 = gate.mean()
        loss_private = loss_cls + self.private_gate_l1_weight * gate_l1
        loss_private.backward()
        self.private_expert_optimizer.step()
        self.local_step += 1

        return float(base_loss + loss_private.item())

    def _compute_expert_prototypes(self, emb, probs, mask):
        emb_mask = emb[mask]
        probs_mask = probs[mask]
        prototypes = []
        for idx in range(self.num_shared_experts):
            w = probs_mask[:, idx]
            prototype = (w.unsqueeze(1) * emb_mask).sum(dim=0) / w.sum().clamp_min(1e-8)
            prototypes.append(prototype)
        return torch.stack(prototypes, dim=0)

    def _compute_mechanism_prototypes(self, emb, mech_matrix, mask):
        emb_mask = emb[mask]
        mech_mask = mech_matrix[mask]
        prototypes = []
        for idx in range(mech_mask.shape[1]):
            w = mech_mask[:, idx]
            proto = (w.unsqueeze(1) * emb_mask).sum(dim=0) / w.sum().clamp_min(1e-8)
            prototypes.append(proto)
        return torch.stack(prototypes, dim=0)

    def export_knowledge_package(self):
        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
            mask = self._get_mask(split="train")
            probs = self._route(emb, use_prior=False)
            # 计算本地专家原型  路由签名  专家置信度和全局置信度  这些都是上传到服务器专家库的知识包内容
            protos = self._compute_expert_prototypes(emb, probs, mask).cpu()
            routing_signature = probs[mask].mean(dim=0).cpu()

            entropy = -(probs[mask] * torch.log(probs[mask].clamp_min(1e-8))).sum(dim=1)
            entropy_norm = entropy / torch.log(
                torch.tensor(float(self.num_shared_experts), device=entropy.device)
            ).clamp_min(1e-8)
            global_confidence = float(
                (1.0 - entropy_norm).mean().clamp(min=0.0, max=1.0).item()
            )

            exp_var = probs[mask].var(dim=0, unbiased=False)
            exp_confidence = (1.0 - exp_var).clamp(min=0.05, max=1.0).cpu()
            private_usage_train = self._estimate_private_usage(emb, mask)

            node_soft_recalc_target, _ = self._get_router_supervision(mask)
            if node_soft_recalc_target is not None:
                node_soft_recalc_target = node_soft_recalc_target.detach().cpu()

        payload = {
            "num_samples": float(self.num_samples),
            "encoder_state": _clone_state_dict(self.model),
            "expert_prototypes": protos,
            "expert_states": [
                _clone_state_dict(expert) for expert in self.shared_experts
            ],
            "routing_signature": routing_signature,
            "expert_confidence": exp_confidence,
            "global_confidence": global_confidence,
            "private_usage_train": float(private_usage_train),
        }
        if node_soft_recalc_target is not None:
            payload["node_soft_recalc_target"] = node_soft_recalc_target
        return payload

    def export_runtime_matrices(self, use_prior=True):
        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
            mask = self._get_mask(split="train")
            probs = self._route(emb, use_prior=use_prior)
            protos = self._compute_expert_prototypes(emb, probs, mask)
            routing_signature = probs[mask].mean(dim=0)

            # Node-level routing and expert ability diagnostics for trace-only evaluation.
            expert_logits = [expert(emb) for expert in self.shared_experts]
            expert_logits = torch.stack(expert_logits, dim=1)  # [N, E, C]
            expert_pred = expert_logits.argmax(dim=2)
            label_expand = self.data.y.view(-1, 1).expand(-1, expert_pred.shape[1])
            expert_node_correct = (expert_pred == label_expand).float()
            expert_node_conf = F.softmax(expert_logits, dim=2).max(dim=2).values

            num_nodes = int(self.data.y.shape[0])
            homophily = torch.full(
                (num_nodes,), 0.5, dtype=torch.float32, device=emb.device
            )
            if hasattr(self.data, "edge_index") and self.data.edge_index.numel() > 0:
                src = self.data.edge_index[0]
                dst = self.data.edge_index[1]
                same_label = (self.data.y[src] == self.data.y[dst]).float()
                degree = torch.zeros(num_nodes, dtype=torch.float32, device=emb.device)
                degree.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
                homophily = torch.zeros(num_nodes, dtype=torch.float32, device=emb.device)
                homophily.scatter_add_(0, src, same_label)
                homophily = homophily / degree.clamp_min(1.0)

        return {
            "routing_signature": routing_signature,
            "expert_prototypes": protos,
            "routing_prior": self.routing_prior,
            "router_temperature": float(self._current_temperature()),
            "router_topk": int(self._current_topk()),
            "routing_prior_mix": float(self._current_routing_prior_mix()),
            "use_prior": bool(use_prior),
            "node_route_probs": probs[mask].detach().cpu(),
            "node_homophily": homophily[mask].detach().cpu(),
            "node_features": self.data.x[mask].detach().cpu(),
            "expert_node_correct": expert_node_correct[mask].detach().cpu(),
            "expert_node_confidence": expert_node_conf[mask].detach().cpu(),
        }

    def _load_blended_state(self, module, global_state, blend_alpha=None):
        local_state = module.state_dict()
        blended = {}
        alpha = float(self.bank_blend if blend_alpha is None else blend_alpha)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        for name, value in local_state.items():
            if name not in global_state:
                blended[name] = value
                continue
            gv = global_state[name].to(value.device, dtype=value.dtype)
            blended[name] = (1.0 - alpha) * value + alpha * gv
        module.load_state_dict(blended, strict=False)

    def load_global_bank(self, payload):
        if payload is None:
            return {"accepted": True, "reason": "empty_payload"}

        # Validation split is preferred for safety checks.
        eval_split = "val"
        val_mask = self._get_mask(split="val")
        if int(val_mask.sum().item()) <= 0:
            eval_split = "train"

        before_eval = self.evaluate(split=eval_split)
        before_acc = None if before_eval is None else float(before_eval["acc"])

        backup_states = [_clone_state_dict(expert) for expert in self.shared_experts]
        backup_routing_prior = self.routing_prior.detach().clone()

        routing_prior = payload.get("routing_prior")
        if (
            routing_prior is not None
            and routing_prior.numel() == self.num_shared_experts
        ):
            rp = routing_prior.to(self.device)
            self.routing_prior = rp / rp.sum().clamp_min(1e-8)

        bank_states = payload.get("bank_states")
        bank_prototypes = payload.get("bank_prototypes")
        if bank_states is None or bank_prototypes is None or len(bank_states) == 0:
            return {"accepted": True, "reason": "no_bank_states"}

        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
            mask = self._get_mask(split="train")
            probs = self._route(emb, use_prior=False)
            local_protos = self._compute_expert_prototypes(emb, probs, mask).cpu()

        applied_count = 0
        best_sims = []
        for local_idx in range(self.num_shared_experts):
            similarities = [
                _cosine_similarity(local_protos[local_idx], bank_prototypes[gid])
                for gid in range(bank_prototypes.shape[0])
            ]
            sim_tensor = torch.tensor(similarities)
            best_gid = int(sim_tensor.argmax().item())
            best_sim = float(sim_tensor[best_gid].item())
            best_sims.append(best_sim)

            if best_sim >= self.bank_sim_threshold_high:
                blend_alpha = min(self.bank_blend, self.bank_blend_high)
            elif best_sim >= self.bank_sim_threshold_low:
                blend_alpha = self.bank_blend
            else:
                continue

            self._load_blended_state(
                self.shared_experts[local_idx],
                bank_states[best_gid],
                blend_alpha=blend_alpha,
            )
            applied_count += 1

        after_eval = self.evaluate(split=eval_split)
        after_acc = None if after_eval is None else float(after_eval["acc"])

        accepted = True
        if (
            before_acc is not None
            and after_acc is not None
            and after_acc + 1e-6 < before_acc
        ):
            for expert, state in zip(self.shared_experts, backup_states):
                expert.load_state_dict(state, strict=False)
            self.routing_prior = backup_routing_prior
            accepted = False

        return {
            "accepted": bool(accepted),
            "eval_split": str(eval_split),
            "before_acc": None if before_acc is None else float(before_acc),
            "after_acc": None if after_acc is None else float(after_acc),
            "applied_experts": int(applied_count),
            "mean_best_sim": float(np.mean(best_sims)) if len(best_sims) > 0 else 0.0,
            "min_best_sim": float(np.min(best_sims)) if len(best_sims) > 0 else 0.0,
        }

    def evaluate(self, split="test"):
        mask = self._get_mask(split=split)
        if int(mask.sum().item()) == 0:
            return None

        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
            probs = self._route(emb, use_prior=True)
            logits, _ = self._moe_logits(emb, probs)
            log_probs = F.log_softmax(logits, dim=1)
            routing_signature = probs[mask].mean(dim=0)
            private_usage = self._estimate_private_usage(emb, mask)

            loss = F.nll_loss(log_probs[mask], self.data.y[mask]).item()
            pred = log_probs[mask].max(dim=1)[1]
            acc = pred.eq(self.data.y[mask]).sum().item() / mask.sum().item()

        return {
            "loss": float(loss),
            "acc": float(acc),
            "private_usage": float(private_usage),
            "routing_signature": routing_signature.detach().cpu(),
        }

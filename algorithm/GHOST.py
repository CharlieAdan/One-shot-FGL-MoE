import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithm.Base import BaseClient, BaseServer
from utils.case_eval import CaseAEvaluator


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


# GHOST算法的核心组件  包括轻量级专家  专家路由器  全局专家库  以及GHOSTServer和GHOSTClient的实现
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
    def __init__(self, match_tau=0.75, max_bank_size=16):
        self.match_tau = match_tau
        self.max_bank_size = max_bank_size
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

    def build(self, uploads):
        if len(uploads) == 0:
            self.cluster_member_meta = []
            return

        expert_items = []
        routing_items = []

        for upload in uploads:
            num_samples = float(upload["num_samples"])
            global_conf = float(upload["global_confidence"])
            protos = upload["expert_prototypes"].float()
            exp_states = upload["expert_states"]
            exp_conf = upload["expert_confidence"].float()

            routing_items.append(
                (num_samples * global_conf, upload["routing_signature"].float())
            )

            for expert_idx in range(protos.shape[0]):
                weight = (
                    num_samples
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

        clusters = []
        # 这里会用原型相似度去聚合专家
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
        # 只保留权重最高的前几个
        clusters.sort(key=lambda x: x["total_weight"], reverse=True)
        clusters = clusters[: self.max_bank_size]

        if len(clusters) == 0:
            self.cluster_member_meta = []
            return
        # 生成全局专家模型
        self.prototypes = torch.stack([c["prototype"].cpu() for c in clusters], dim=0)
        self.expert_states = [
            _weighted_average_state_dict(c["state_items"]) for c in clusters
        ]
        self.cluster_member_meta = [copy.deepcopy(c["members"]) for c in clusters]

        if len(routing_items) > 0:
            self.routing_prior = _weighted_average_state_dict(
                [(w, {"r": r}) for w, r in routing_items]
            )["r"]
            self.routing_prior = (
                self.routing_prior / self.routing_prior.sum().clamp_min(1e-8)
            )


class GHOSTServer(BaseServer):
    """
    Mixture of Relational Experts for one-shot FGL.
    """

    def __init__(self, args, clients, model, data, logger):
        super(GHOSTServer, self).__init__(args, clients, model, data, logger)
        self.args = args
        self.device = torch.device(
            "cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu"
        )
        self.bank = GlobalExpertBank(
            match_tau=args.expert_match_tau, max_bank_size=args.global_bank_size
        )
        self.case_a_evaluator = None
        case_eval_dir = getattr(args, "case_eval_dir", None)
        trace_base = case_eval_dir if case_eval_dir is not None else args.logs_dir
        self.matrix_trace_dir = os.path.join(trace_base, "matrix_trace_json")
        self.trace_round = 0
        self._client_after_receive_cache = {}
        if case_eval_dir is not None:
            evaluator = CaseAEvaluator(case_eval_dir, logger=logger)
            if evaluator.is_ready():
                self.case_a_evaluator = evaluator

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

        uploads = []
        local_stage = []
        encoder_state_items = []
        for cid in self.sampled_clients:
            package = self.clients[cid].export_knowledge_package()
            package["client_id"] = int(cid)
            uploads.append(package)

            local_stage.append(
                {
                    "client_id": int(cid),
                    "routing_signature": package["routing_signature"],
                    "expert_prototypes": package["expert_prototypes"],
                    "expert_confidence": package["expert_confidence"],
                    "global_confidence": package["global_confidence"],
                }
            )

            weight = float(package["num_samples"]) * float(package["global_confidence"])
            encoder_state_items.append((max(weight, 1e-6), package["encoder_state"]))

        if len(encoder_state_items) > 0:
            avg_encoder = _weighted_average_state_dict(encoder_state_items)
            self.model.load_state_dict(avg_encoder, strict=False)

        self.bank.build(uploads)
        num_bank_experts = (
            0 if self.bank.prototypes is None else int(self.bank.prototypes.shape[0])
        )
        print("global expert bank size : " + str(num_bank_experts))
        self.logger.write_global_expert_bank_size(num_bank_experts)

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

        if self.case_a_evaluator is not None:
            metrics = self.case_a_evaluator.evaluate_and_export(uploads, self.bank)
            if metrics is not None:
                server_stage["case_a_eval"] = metrics.get("case_matrices", {})
                print(
                    "case_a_eval aligned_abs_pearson : "
                    + format(metrics["aligned_abs_pearson"], ".4f")
                )
                print(
                    "case_a_eval aligned_signed_pearson : "
                    + format(metrics["aligned_signed_pearson"], ".4f")
                )
                print(
                    "case_a_eval positive_pair_ratio : "
                    + format(metrics["positive_pair_ratio"], ".4f")
                )
                print(
                    "case_a_eval routing_aligned_acc : "
                    + format(metrics["routing_aligned_acc"], ".4f")
                )
                print(
                    "case_a_eval cluster_purity : "
                    + format(metrics["cluster_purity"], ".4f")
                )
                print(
                    "case_a_eval cluster_matching_acc : "
                    + format(metrics["cluster_matching_acc"], ".4f")
                )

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
        self.logger.write_message(
            "case_a_eval matrix_trace_dir : " + self.matrix_trace_dir
        )

    def global_evaluate(self):
        client_losses = []
        client_accs = []
        for client in self.clients:
            result = client.evaluate(split="test")
            if result is None:
                continue
            client_losses.append(result["loss"])
            client_accs.append(result["acc"])

        if len(client_accs) == 0:
            return super(GHOSTServer, self).global_evaluate()

        mean_loss = float(sum(client_losses) / len(client_losses))
        mean_acc = float(sum(client_accs) / len(client_accs))
        worst_acc = float(min(client_accs))

        print("client_mean_test_loss : " + format(mean_loss, ".4f"))
        print("client_mean_test_acc : " + format(mean_acc, ".4f"))
        print("client_worst_test_acc : " + format(worst_acc, ".4f"))

        self.logger.write_client_mean_test_loss(mean_loss)
        self.logger.write_client_mean_test_acc(mean_acc)
        self.logger.write_client_worst_test_acc(worst_acc)


class GHOSTClient(BaseClient):
    def __init__(self, args, model, data):
        super(GHOSTClient, self).__init__(args, model, data)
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
        self.router_temperature_schedule = str(
            getattr(args, "router_temperature_schedule", "linear")
        ).lower()
        self.router_topk = int(max(0, getattr(args, "router_topk", 0)))
        self.routing_prior_mix = args.routing_prior_mix
        self.bank_blend = args.bank_blend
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
        self.private_gate_enabled = int(getattr(args, "private_gate_enabled", 1)) == 1
        self.local_step = 0
        self.total_local_steps = max(1, int(args.num_rounds) * int(args.T_L))

        hidden_dim = self._infer_hidden_dim()
        rank = min(args.expert_rank, hidden_dim)

        self.shared_experts = nn.ModuleList(
            [
                LightweightExpert(
                    hidden_dim, self.num_classes, rank=rank, dropout=args.expert_dropout
                ).to(self.device)
                for _ in range(self.num_shared_experts)
            ]
        )
        self.private_expert = LightweightExpert(
            hidden_dim, self.num_classes, rank=rank, dropout=args.expert_dropout
        ).to(self.device)
        if self.private_gate_enabled:
            self.private_gate = nn.Linear(hidden_dim, 1).to(self.device)
        else:
            self.private_gate = None
        self.router = ExpertRouter(hidden_dim, self.num_shared_experts).to(self.device)

        expert_params = (
            list(self.shared_experts.parameters())
            + list(self.private_expert.parameters())
            + list(self.router.parameters())
        )
        if self.private_gate is not None:
            expert_params += list(self.private_gate.parameters())
        self.expert_optimizer = torch.optim.Adam(
            expert_params, lr=args.learning_rate, weight_decay=args.weight_decay
        )

        self.routing_prior = (
            torch.ones(self.num_shared_experts, device=self.device)
            / self.num_shared_experts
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

    def _route(self, emb, use_prior=True, temperature=None):
        prior = None
        if use_prior:
            prior = self.routing_prior
        router_temp = (
            self._current_temperature() if temperature is None else temperature
        )
        probs = self.router(emb, prior=prior, temperature=router_temp)
        if use_prior:
            probs = (
                1.0 - self.routing_prior_mix
            ) * probs + self.routing_prior_mix * self.routing_prior.unsqueeze(0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        topk = min(int(self.router_topk), self.num_shared_experts)
        if topk > 0 and topk < self.num_shared_experts:
            top_vals, top_idx = torch.topk(probs, k=topk, dim=1)
            masked = torch.zeros_like(probs)
            masked.scatter_(1, top_idx, top_vals)
            probs = masked / masked.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return probs

    # 对所有共享专家做embedding的预测  根据路由权重加权求和得到共享专家的输出  再和私有专家的输出按权重融合得到最终的logits
    def _moe_logits(self, emb, probs):
        expert_logits = [expert(emb) for expert in self.shared_experts]
        expert_logits = torch.stack(expert_logits, dim=1)
        shared_logits = (probs.unsqueeze(-1) * expert_logits).sum(dim=1)
        private_logits = self.private_expert(emb)
        if self.private_gate is not None:
            gate = torch.sigmoid(self.private_gate(emb))
            logits = (1.0 - gate) * shared_logits + gate * private_logits
        else:
            logits = (
                1.0 - self.private_weight
            ) * shared_logits + self.private_weight * private_logits
        return logits, expert_logits

    def train(self):
        # 1) Shared encoder update (keeps compatibility with original backbone optimization)
        base_loss = super(GHOSTClient, self).train()
        # backbone的训练逻辑沿用原始框架

        # 2) MoE experts/router update
        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)

        emb = emb.detach()
        train_mask = self._get_mask(split="train")
        probs = self._route(emb, use_prior=True)
        logits, _ = self._moe_logits(emb, probs)

        self.expert_optimizer.zero_grad()
        log_probs = F.log_softmax(logits, dim=1)
        loss_cls = F.nll_loss(log_probs[train_mask], self.data.y[train_mask])

        entropy = (
            -(probs[train_mask] * torch.log(probs[train_mask].clamp_min(1e-8)))
            .sum(dim=1)
            .mean()
        )
        expert_load = probs[train_mask].mean(dim=0)
        target = torch.ones_like(expert_load) / self.num_shared_experts
        balance = ((expert_load - target) ** 2).sum()
        ent_weight, bal_weight = self._current_regularization_weights()

        loss_moe = loss_cls + ent_weight * entropy + bal_weight * balance
        loss_moe.backward()
        self.expert_optimizer.step()
        self.local_step += 1

        return float(base_loss + loss_moe.item())

    def _compute_expert_prototypes(self, emb, probs, mask):
        emb_mask = emb[mask]
        probs_mask = probs[mask]
        prototypes = []
        for idx in range(self.num_shared_experts):
            w = probs_mask[:, idx]
            prototype = (w.unsqueeze(1) * emb_mask).sum(dim=0) / w.sum().clamp_min(1e-8)
            prototypes.append(prototype)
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

        return {
            "num_samples": float(self.num_samples),
            "encoder_state": _clone_state_dict(self.model),
            "expert_prototypes": protos,
            "expert_states": [
                _clone_state_dict(expert) for expert in self.shared_experts
            ],
            "routing_signature": routing_signature,
            "expert_confidence": exp_confidence,
            "global_confidence": global_confidence,
        }

    def export_runtime_matrices(self, use_prior=True):
        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
            mask = self._get_mask(split="train")
            probs = self._route(emb, use_prior=use_prior)
            protos = self._compute_expert_prototypes(emb, probs, mask)
            routing_signature = probs[mask].mean(dim=0)

        return {
            "routing_signature": routing_signature,
            "expert_prototypes": protos,
            "routing_prior": self.routing_prior,
            "router_temperature": float(self._current_temperature()),
            "router_topk": int(self.router_topk),
            "use_prior": bool(use_prior),
        }

    def _load_blended_state(self, module, global_state):
        local_state = module.state_dict()
        blended = {}
        alpha = float(self.bank_blend)
        for name, value in local_state.items():
            if name not in global_state:
                blended[name] = value
                continue
            gv = global_state[name].to(value.device, dtype=value.dtype)
            blended[name] = (1.0 - alpha) * value + alpha * gv
        module.load_state_dict(blended, strict=False)

    def load_global_bank(self, payload):
        if payload is None:
            return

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
            return

        self.model.eval()
        with torch.no_grad():
            emb, _ = self.model(self.data)
            mask = self._get_mask(split="train")
            probs = self._route(emb, use_prior=False)
            local_protos = self._compute_expert_prototypes(emb, probs, mask).cpu()

        for local_idx in range(self.num_shared_experts):
            similarities = [
                _cosine_similarity(local_protos[local_idx], bank_prototypes[gid])
                for gid in range(bank_prototypes.shape[0])
            ]
            best_gid = int(torch.tensor(similarities).argmax().item())
            self._load_blended_state(
                self.shared_experts[local_idx], bank_states[best_gid]
            )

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

            loss = F.nll_loss(log_probs[mask], self.data.y[mask]).item()
            pred = log_probs[mask].max(dim=1)[1]
            acc = pred.eq(self.data.y[mask]).sum().item() / mask.sum().item()

        return {"loss": float(loss), "acc": float(acc)}

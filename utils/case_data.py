import glob
import json
import os

import numpy as np
import torch
from torch_geometric.data import Data

from datasets.dataset_loader import load_dataset
from datasets.partition import dirichlet_partitioner, get_subgraph_by_node
from datasets.processing import split_train_val_test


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

    ####
    def _build_case_a(self, case_dir):
        base_name = getattr(self.args, "case_a_base_dataset", "cora")
        base_data = self._load_base_graph(base_name)
        clients_data = self._partition_clients(base_data)

        mechanism_names = [
            "community_dominant",
            "boundary_dominant",
            "heterophily_dominant",
            "feature_dominant",
        ]
        mech_alpha = float(getattr(self.args, "case_mechanism_alpha", 0.7))

        oracle_weights = []
        for cid, data in enumerate(clients_data):
            weights = self._sample_case_a_weights(cid, num_mechanisms=4)
            # 采样四维权重根据权重对四种机制进行变换  得到每个客户端的图结构和特征  这些都是上传到服务器专家库的知识包内容
            oracle_weights.append(weights)

            data = self._apply_community_dominant(data, float(weights[0]))
            data = self._apply_boundary_dominant(data, float(weights[1]))
            data = self._apply_heterophily_dominant(data, float(weights[2]))
            data = self._apply_feature_dominant(data, float(weights[3]))
            data.edge_index = _normalize_edge_index(data.edge_index, data.num_nodes)
            clients_data[cid] = data

        np.savez(
            os.path.join(case_dir, "oracle_case_a_eval.npz"),
            mechanism_names=np.asarray(mechanism_names),
            oracle_mixture=np.asarray(oracle_weights, dtype=np.float32),
        )

        oracle_arr = np.asarray(oracle_weights, dtype=np.float32)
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

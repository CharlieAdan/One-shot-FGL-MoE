import numpy as np
import torch
from torch_geometric.data import Data


def _balanced_counts(total, parts):
    parts = max(1, int(parts))
    base = [int(total) // parts for _ in range(parts)]
    for i in range(int(total) % parts):
        base[i] += 1
    return base


def _make_masks(num_nodes, split, rng):
    split = [float(v) for v in split]
    total = max(1e-8, sum(split))
    split = [v / total for v in split]

    order = np.arange(num_nodes, dtype=np.int64)
    rng.shuffle(order)

    n_train = int(round(num_nodes * split[0]))
    n_val = int(round(num_nodes * split[1]))
    n_train = min(max(1, n_train), num_nodes)
    n_val = min(max(1, n_val), max(1, num_nodes - n_train))
    n_test = max(0, num_nodes - n_train - n_val)

    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val : n_train + n_val + n_test]

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[torch.from_numpy(train_idx)] = True
    val_mask[torch.from_numpy(val_idx)] = True
    test_mask[torch.from_numpy(test_idx)] = True

    if int(test_mask.sum().item()) == 0:
        test_mask[val_mask] = True
        val_mask[:] = False

    return train_mask, val_mask, test_mask


def _to_edge_index(src, dst, num_nodes):
    if len(src) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    valid = (
        (edge_index[0] >= 0)
        & (edge_index[1] >= 0)
        & (edge_index[0] < num_nodes)
        & (edge_index[1] < num_nodes)
    )
    edge_index = edge_index[:, valid]
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.unique(edge_index, dim=1)


def _generate_sbm_edges(community_id, avg_degree, homophily, rng):
    num_nodes = int(community_id.shape[0])
    num_communities = int(np.max(community_id)) + 1

    groups = [np.where(community_id == cid)[0] for cid in range(num_communities)]
    mean_group = float(np.mean([max(1, g.size) for g in groups]))

    p_in = float(
        np.clip(
            (avg_degree * max(homophily, 0.05)) / max(1.0, mean_group - 1.0), 0.01, 0.95
        )
    )
    p_out = float(
        np.clip(
            (avg_degree * max(1.0 - homophily, 0.01))
            / max(1.0, num_nodes - mean_group),
            0.0005,
            0.2,
        )
    )

    src = []
    dst = []

    for cid, nodes in enumerate(groups):
        if nodes.size <= 1:
            continue
        n = nodes.size
        tri = np.triu(rng.random((n, n)) < p_in, k=1)
        rr, cc = np.where(tri)
        if rr.size > 0:
            u = nodes[rr]
            v = nodes[cc]
            src.extend(u.tolist())
            dst.extend(v.tolist())
            src.extend(v.tolist())
            dst.extend(u.tolist())

        # Keep each community weakly connected.
        perm = nodes.copy()
        rng.shuffle(perm)
        for i in range(perm.size - 1):
            u = int(perm[i])
            v = int(perm[i + 1])
            src.extend([u, v])
            dst.extend([v, u])

        for other_cid in range(cid + 1, num_communities):
            other = groups[other_cid]
            if other.size == 0:
                continue
            cross = rng.random((nodes.size, other.size)) < p_out
            rr2, cc2 = np.where(cross)
            if rr2.size == 0:
                continue
            u = nodes[rr2]
            v = other[cc2]
            src.extend(u.tolist())
            dst.extend(v.tolist())
            src.extend(v.tolist())
            dst.extend(u.tolist())

    return _to_edge_index(src, dst, num_nodes)


def _sample_labels(community_id, num_classes, homophily, rng):
    num_nodes = int(community_id.shape[0])
    labels = np.zeros(num_nodes, dtype=np.int64)
    num_classes = max(2, int(num_classes))

    for cid in np.unique(community_id):
        nodes = np.where(community_id == cid)[0]
        if nodes.size == 0:
            continue
        dominant = int(cid) % num_classes
        probs = np.ones(num_classes, dtype=np.float64)
        probs *= (1.0 - float(np.clip(homophily, 0.05, 0.98))) / max(1, num_classes - 1)
        probs[dominant] = float(np.clip(homophily, 0.05, 0.98))
        probs /= probs.sum()
        labels[nodes] = rng.choice(num_classes, size=nodes.size, p=probs)
    return labels


def _sample_features(labels, community_id, feature_dim, noise_scale, rng):
    num_nodes = int(labels.shape[0])
    num_classes = int(np.max(labels)) + 1
    num_communities = int(np.max(community_id)) + 1

    class_centers = rng.normal(0.0, 1.0, size=(num_classes, feature_dim)).astype(
        np.float32
    )
    comm_bias = rng.normal(0.0, 0.6, size=(num_communities, feature_dim)).astype(
        np.float32
    )

    x = class_centers[labels] + comm_bias[community_id]
    x += rng.normal(0.0, float(noise_scale), size=(num_nodes, feature_dim)).astype(
        np.float32
    )
    return x


def generate_synthetic_graph(
    graph_model,
    num_nodes,
    num_classes,
    feature_dim,
    num_communities,
    avg_degree,
    homophily,
    feature_noise,
    split,
    seed,
):
    graph_model = str(graph_model).lower()
    if graph_model != "sbm":
        raise ValueError("Only 'sbm' graph_model is supported in this implementation.")

    rng = np.random.default_rng(int(seed))
    num_nodes = int(max(64, num_nodes))
    num_communities = int(max(2, min(num_communities, num_nodes)))
    num_classes = int(max(2, num_classes))
    feature_dim = int(max(8, feature_dim))

    counts = _balanced_counts(num_nodes, num_communities)
    community_id = np.zeros(num_nodes, dtype=np.int64)
    offset = 0
    for cid, count in enumerate(counts):
        community_id[offset : offset + count] = int(cid)
        offset += count

    labels = _sample_labels(community_id, num_classes, homophily, rng)
    edge_index = _generate_sbm_edges(community_id, avg_degree, homophily, rng)
    x = _sample_features(labels, community_id, feature_dim, feature_noise, rng)

    data = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(labels, dtype=torch.long),
    )
    data.community_id = torch.tensor(community_id, dtype=torch.long)

    train_mask, val_mask, test_mask = _make_masks(num_nodes, split, rng)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data

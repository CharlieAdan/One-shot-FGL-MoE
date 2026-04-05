import numpy as np


def _normalize_unit(values):
    arr = np.asarray(values, dtype=np.float32)
    v_min = float(arr.min()) if arr.size > 0 else 0.0
    v_max = float(arr.max()) if arr.size > 0 else 1.0
    if v_max - v_min < 1e-12:
        return np.ones_like(arr, dtype=np.float32)
    return ((arr - v_min) / (v_max - v_min)).astype(np.float32)


def _build_neighbors(edge_index, num_nodes):
    neighbors = [[] for _ in range(num_nodes)]
    if edge_index.size == 0:
        return neighbors
    row = edge_index[0]
    col = edge_index[1]
    for src, dst in zip(row.tolist(), col.tolist()):
        neighbors[int(src)].append(int(dst))
    return neighbors


def generate_synthetic_node_scores(data, latent_strength=0.8):
    num_nodes = int(data.num_nodes)
    edge_np = (
        data.edge_index.cpu().numpy()
        if data.edge_index.numel() > 0
        else np.zeros((2, 0), dtype=np.int64)
    )
    labels = data.y.view(-1).long().cpu().numpy()

    if hasattr(data, "community_id"):
        community_id = data.community_id.view(-1).long().cpu().numpy()
    else:
        community_id = labels.copy()

    neighbors = _build_neighbors(edge_np, num_nodes)

    heterophily = np.zeros(num_nodes, dtype=np.float32)
    boundary = np.zeros(num_nodes, dtype=np.float32)
    community = np.zeros(num_nodes, dtype=np.float32)

    num_communities = int(np.max(community_id)) + 1 if community_id.size > 0 else 1
    for i in range(num_nodes):
        nbr = neighbors[i]
        if len(nbr) == 0:
            heterophily[i] = 0.0
            boundary[i] = 0.0
            community[i] = 0.0
            continue

        nbr = np.asarray(nbr, dtype=np.int64)
        nbr_labels = labels[nbr]
        heterophily[i] = float(np.mean(nbr_labels != labels[i]))

        nbr_comms = community_id[nbr]
        counts = np.bincount(nbr_comms, minlength=num_communities).astype(np.float64)
        probs = counts / max(1.0, float(counts.sum()))
        valid = probs > 0
        boundary[i] = float(-(probs[valid] * np.log(probs[valid] + 1e-9)).sum())
        community[i] = float(np.mean(nbr_comms == community_id[i]))

    x_np = data.x.cpu().numpy()
    if x_np.ndim == 1:
        x_np = x_np.reshape(-1, 1)

    feature_score = np.zeros(num_nodes, dtype=np.float32)
    for cid in np.unique(community_id):
        idx = np.where(community_id == cid)[0]
        if idx.size == 0:
            continue
        center = x_np[idx].mean(axis=0, keepdims=True)
        dist2 = np.sum((x_np[idx] - center) ** 2, axis=1)
        dist_score = 1.0 / (1.0 + dist2)
        feature_score[idx] = dist_score.astype(np.float32)

    raw = np.stack(
        [
            _normalize_unit(community),
            _normalize_unit(boundary),
            _normalize_unit(heterophily),
            _normalize_unit(feature_score),
        ],
        axis=1,
    )

    latent_strength = float(np.clip(latent_strength, 0.0, 1.0))
    latent = np.full((num_nodes, 4), 0.05, dtype=np.float32)
    latent_idx = community_id % 4
    latent[np.arange(num_nodes), latent_idx] = 1.0
    latent = latent / np.maximum(latent.sum(axis=1, keepdims=True), 1e-8)

    fused = (1.0 - latent_strength) * raw + latent_strength * latent

    scores = {
        "community": fused[:, 0].astype(np.float32),
        "boundary": fused[:, 1].astype(np.float32),
        "heterophily": fused[:, 2].astype(np.float32),
        "feature_score": fused[:, 3].astype(np.float32),
        "feature_cluster": community_id.astype(np.int64),
    }
    return scores

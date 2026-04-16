import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np


SEMANTIC_NAMES = ["Community", "Boundary", "Heterophily", "Feature"]


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_array(value):
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return arr


def _bounded_mask(score, mode="high", min_ratio=0.1, max_ratio=0.4):
    score = np.asarray(score, dtype=np.float32).reshape(-1)
    n = int(score.shape[0])
    if n <= 0:
        return np.zeros((0,), dtype=bool)

    min_k = max(1, int(np.ceil(min_ratio * n)))
    max_k = max(min_k, int(np.floor(max_ratio * n)))
    if mode == "high":
        order = np.argsort(score)[::-1]
    else:
        order = np.argsort(score)
    k = min(max_k, max(min_k, int(0.3 * n)))
    chosen = order[:k]
    mask = np.zeros((n,), dtype=bool)
    mask[chosen] = True
    return mask


def _feature_mask_from_x(x, min_ratio=0.1, max_ratio=0.4):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] <= 0:
        return np.zeros((0,), dtype=bool)
    center = np.mean(x, axis=0, keepdims=True)
    z = x - center
    score = np.sqrt(np.sum(z * z, axis=1))
    return _bounded_mask(score, mode="high", min_ratio=min_ratio, max_ratio=max_ratio)


def _build_semantic_masks(client_payload):
    hom = _safe_array(client_payload.get("node_homophily"))
    x = _safe_array(client_payload.get("node_features"))

    if hom is None:
        return None, {
            "reason": "missing_node_homophily",
            "coverage": 0.0,
        }

    hom = hom.astype(np.float32).reshape(-1)
    n = int(hom.shape[0])
    if n <= 0:
        return None, {
            "reason": "empty_node_homophily",
            "coverage": 0.0,
        }

    community = _bounded_mask(hom, mode="high", min_ratio=0.1, max_ratio=0.4)
    hetero = _bounded_mask(hom, mode="low", min_ratio=0.1, max_ratio=0.4)

    boundary = (hom >= 0.4) & (hom <= 0.6)
    b_cnt = int(np.sum(boundary))
    b_min = max(1, int(np.ceil(0.1 * n)))
    b_max = max(b_min, int(np.floor(0.4 * n)))
    if b_cnt < b_min or b_cnt > b_max:
        dev = np.abs(hom - 0.5)
        boundary = _bounded_mask(-dev, mode="high", min_ratio=0.1, max_ratio=0.4)

    if x is not None and x.shape[0] == n:
        feature = _feature_mask_from_x(x, min_ratio=0.1, max_ratio=0.4)
    else:
        dev = np.abs(hom - np.mean(hom))
        feature = _bounded_mask(dev, mode="high", min_ratio=0.1, max_ratio=0.4)

    masks = {
        "community": community,
        "boundary": boundary,
        "heterophily": hetero,
        "feature": feature,
    }
    counts = {name: int(np.sum(mask)) for name, mask in masks.items()}
    coverage = float(sum(counts.values())) / float(max(1, n) * len(masks))
    return masks, {
        "reason": "ok",
        "coverage": coverage,
        "counts": counts,
        "num_nodes": n,
    }


def _normalize_columns(mat):
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim != 2:
        return mat
    denom = np.clip(np.sum(mat, axis=0, keepdims=True), 1e-8, None)
    return mat / denom


def _compute_router_preference(client_payload, masks):
    probs = _safe_array(client_payload.get("node_route_probs"))
    if probs is None:
        probs = _safe_array(client_payload.get("routing_probs"))

    sig = _safe_array(client_payload.get("routing_signature"))

    if probs is None and sig is None:
        return None, "missing_probs_and_signature"
    if probs is None:
        sig = np.asarray(sig, dtype=np.float32).reshape(1, -1)
        out = np.repeat(sig.T, len(SEMANTIC_NAMES), axis=1)
        out = _normalize_columns(out)
        return out, "signature_only"

    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim != 2:
        return None, "invalid_probs_shape"

    if masks is None:
        mean_probs = np.mean(probs, axis=0, keepdims=True)
        out = np.repeat(mean_probs.T, len(SEMANTIC_NAMES), axis=1)
        out = _normalize_columns(out)
        return out, "probs_without_semantic_masks"

    out = np.zeros((probs.shape[1], len(SEMANTIC_NAMES)), dtype=np.float32)
    for sem_idx, key in enumerate(["community", "boundary", "heterophily", "feature"]):
        mask = masks[key]
        if int(np.sum(mask)) <= 0:
            continue
        out[:, sem_idx] = np.mean(probs[mask], axis=0)
    out = _normalize_columns(out)
    return out, "ok"


def _compute_expert_ability(client_payload, masks):
    # Preferred explicit metric: per-node per-expert correctness (N, E).
    correct = _safe_array(client_payload.get("expert_node_correct"))
    if correct is not None:
        correct = np.asarray(correct, dtype=np.float32)
        if correct.ndim == 2:
            if masks is None:
                out = np.repeat(np.mean(correct, axis=0, keepdims=True).T, len(SEMANTIC_NAMES), axis=1)
                return out, "correct_without_semantic_masks"
            out = np.zeros((correct.shape[1], len(SEMANTIC_NAMES)), dtype=np.float32)
            for sem_idx, key in enumerate(["community", "boundary", "heterophily", "feature"]):
                mask = masks[key]
                if int(np.sum(mask)) <= 0:
                    continue
                out[:, sem_idx] = np.mean(correct[mask], axis=0)
            return out, "ok"

    # Fallback for legacy trace: use local expert confidence proxy if available.
    conf = _safe_array(client_payload.get("expert_node_confidence"))
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)
        if conf.ndim == 2:
            if masks is None:
                out = np.repeat(np.mean(conf, axis=0, keepdims=True).T, len(SEMANTIC_NAMES), axis=1)
                return out, "confidence_without_semantic_masks"
            out = np.zeros((conf.shape[1], len(SEMANTIC_NAMES)), dtype=np.float32)
            for sem_idx, key in enumerate(["community", "boundary", "heterophily", "feature"]):
                mask = masks[key]
                if int(np.sum(mask)) <= 0:
                    continue
                out[:, sem_idx] = np.mean(conf[mask], axis=0)
            return out, "confidence_proxy"

    return None, "missing_expert_ability_fields"


def _collect_client_map(payload):
    out = {}
    for item in payload.get("clients", []):
        cid = int(item.get("client_id", -1))
        if cid < 0:
            continue
        if "snapshot" in item and isinstance(item["snapshot"], dict):
            out[cid] = dict(item["snapshot"])
        else:
            cp = dict(item)
            cp.pop("client_id", None)
            out[cid] = cp
    return out


def _pick_latest(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    return paths[-1]


def _plot_matrix(mat, title, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    if mat is None or mat.size == 0:
        plt.title(title + " (no data)")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        return
    im = plt.imshow(mat, cmap="viridis", aspect="auto")
    plt.xticks(range(len(SEMANTIC_NAMES)), SEMANTIC_NAMES)
    plt.yticks(range(mat.shape[0]), [f"Expert {i}" for i in range(mat.shape[0])])
    plt.title(title)
    plt.colorbar(im)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = float(mat[i, j])
            plt.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.5 else "black", fontsize=8)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def _mean_over_clients(mats):
    mats = [m for m in mats if m is not None]
    if not mats:
        return None
    return np.mean(np.stack(mats, axis=0), axis=0)


def main():
    parser = argparse.ArgumentParser(description="Verify expert preference from existing matrix trace files only.")
    parser.add_argument("--trace_dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="expert_preference_results.json")
    parser.add_argument("--plot_dir", type=str, default="preference_plots")
    args = parser.parse_args()

    trace_dir = os.path.abspath(os.path.expanduser(args.trace_dir))
    if not os.path.isdir(trace_dir):
        raise FileNotFoundError("trace_dir not found: " + trace_dir)

    init_path = _pick_latest(os.path.join(trace_dir, "client_init_*.json"))
    after_recv_path = _pick_latest(os.path.join(trace_dir, "client_after_receive_round_*.json"))
    local_path = _pick_latest(os.path.join(trace_dir, "client_local_round_*.json"))

    if local_path is None:
        raise FileNotFoundError("missing client_local_round_*.json in: " + trace_dir)

    if init_path is not None:
        init_payload = _load_json(init_path)
        init_tag = os.path.basename(init_path)
    elif after_recv_path is not None:
        init_payload = _load_json(after_recv_path)
        init_tag = os.path.basename(after_recv_path)
    else:
        raise FileNotFoundError("missing both client_init_*.json and client_after_receive_round_*.json")

    trained_payload = _load_json(local_path)

    init_map = _collect_client_map(init_payload)
    trained_map = _collect_client_map(trained_payload)
    cids = sorted(set(init_map.keys()) & set(trained_map.keys()))
    if len(cids) <= 0:
        raise RuntimeError("no overlapping clients between init and trained trace files")

    per_client = []
    init_router_mats = []
    trained_router_mats = []
    init_ability_mats = []
    trained_ability_mats = []
    drift_rows = []

    for cid in cids:
        init_c = init_map[cid]
        trained_c = trained_map[cid]

        masks, mask_meta = _build_semantic_masks(trained_c)

        init_router, init_router_note = _compute_router_preference(init_c, masks)
        trained_router, trained_router_note = _compute_router_preference(trained_c, masks)

        init_ability, init_ability_note = _compute_expert_ability(init_c, masks)
        trained_ability, trained_ability_note = _compute_expert_ability(trained_c, masks)

        init_sig = _safe_array(init_c.get("routing_signature"))
        trained_sig = _safe_array(trained_c.get("routing_signature"))
        sig_l2 = None
        if init_sig is not None and trained_sig is not None and init_sig.shape == trained_sig.shape:
            sig_l2 = float(np.linalg.norm(init_sig.astype(np.float32) - trained_sig.astype(np.float32)))

        if init_router is not None:
            init_router_mats.append(init_router)
        if trained_router is not None:
            trained_router_mats.append(trained_router)
        if init_ability is not None:
            init_ability_mats.append(init_ability)
        if trained_ability is not None:
            trained_ability_mats.append(trained_ability)

        per_client.append(
            {
                "client_id": int(cid),
                "semantic_mask_meta": mask_meta,
                "routing_signature_l2_init_to_trained": sig_l2,
                "router_preference_init": None if init_router is None else init_router.tolist(),
                "router_preference_trained": None if trained_router is None else trained_router.tolist(),
                "expert_ability_init": None if init_ability is None else init_ability.tolist(),
                "expert_ability_trained": None if trained_ability is None else trained_ability.tolist(),
                "notes": {
                    "router_init": init_router_note,
                    "router_trained": trained_router_note,
                    "ability_init": init_ability_note,
                    "ability_trained": trained_ability_note,
                },
            }
        )

        if sig_l2 is not None:
            drift_rows.append(sig_l2)

    mean_init_router = _mean_over_clients(init_router_mats)
    mean_trained_router = _mean_over_clients(trained_router_mats)
    mean_init_ability = _mean_over_clients(init_ability_mats)
    mean_trained_ability = _mean_over_clients(trained_ability_mats)

    os.makedirs(args.plot_dir, exist_ok=True)
    _plot_matrix(mean_init_router, "Router Preference (Init)", os.path.join(args.plot_dir, "router_init_preference.png"))
    _plot_matrix(mean_trained_router, "Router Preference (Trained)", os.path.join(args.plot_dir, "router_trained_preference.png"))
    _plot_matrix(mean_init_ability, "Expert Ability (Init)", os.path.join(args.plot_dir, "ability_init_preference.png"))
    _plot_matrix(mean_trained_ability, "Expert Ability (Trained)", os.path.join(args.plot_dir, "ability_trained_preference.png"))

    out = {
        "meta": {
            "trace_dir": trace_dir,
            "init_source": init_tag,
            "trained_source": os.path.basename(local_path),
            "num_clients": len(cids),
        },
        "summary": {
            "routing_signature_l2_mean": None if len(drift_rows) == 0 else float(np.mean(np.asarray(drift_rows, dtype=np.float32))),
            "routing_signature_l2_min": None if len(drift_rows) == 0 else float(np.min(np.asarray(drift_rows, dtype=np.float32))),
            "routing_signature_l2_max": None if len(drift_rows) == 0 else float(np.max(np.asarray(drift_rows, dtype=np.float32))),
            "mean_router_preference_init": None if mean_init_router is None else mean_init_router.tolist(),
            "mean_router_preference_trained": None if mean_trained_router is None else mean_trained_router.tolist(),
            "mean_expert_ability_init": None if mean_init_ability is None else mean_init_ability.tolist(),
            "mean_expert_ability_trained": None if mean_trained_ability is None else mean_trained_ability.tolist(),
        },
        "per_client": per_client,
        "plots": {
            "router_init": os.path.join(args.plot_dir, "router_init_preference.png"),
            "router_trained": os.path.join(args.plot_dir, "router_trained_preference.png"),
            "ability_init": os.path.join(args.plot_dir, "ability_init_preference.png"),
            "ability_trained": os.path.join(args.plot_dir, "ability_trained_preference.png"),
        },
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("Trace-based preference verification done.")
    print("trace_dir : " + trace_dir)
    print("init_src  : " + init_tag)
    print("trained   : " + os.path.basename(local_path))
    print("clients   : " + str(len(cids)))
    if len(drift_rows) > 0:
        print("routing_signature_l2_mean : " + format(float(np.mean(np.asarray(drift_rows))), ".6f"))
    print("saved json: " + os.path.abspath(args.output))


if __name__ == "__main__":
    main()

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def _plot_client_perf(full_payload, out_dir):
    cids = np.asarray(full_payload.get("client_ids", []), dtype=np.int64)
    acc = np.asarray(full_payload.get("client_acc", []), dtype=np.float32)
    private_usage = np.asarray(full_payload.get("private_usage", []), dtype=np.float32)
    tail_set = set(int(x) for x in full_payload.get("tail_clients", []))

    if cids.size == 0 or acc.size == 0:
        return None

    order = np.argsort(cids)
    cids = cids[order]
    acc = acc[order]
    if private_usage.size == cids.size:
        private_usage = private_usage[order]
    else:
        private_usage = np.zeros_like(acc)

    colors = ["#d62728" if int(cid) in tail_set else "#1f77b4" for cid in cids]

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    x = np.arange(cids.size)

    ax1.bar(x, acc, color=colors, alpha=0.85, label="Test Acc")
    ax1.set_ylabel("Test Accuracy")
    ax1.set_xlabel("Client ID")
    ax1.set_ylim(0.0, min(1.0, max(0.05, float(np.max(acc)) + 0.1)))
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(int(v)) for v in cids], rotation=0)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, private_usage, color="#2ca02c", marker="o", linewidth=2, label="Private Usage")
    ax2.set_ylabel("Private Usage")
    ax2.set_ylim(0.0, 1.0)

    mean_acc = float(np.mean(acc))
    worst_acc = float(np.min(acc))
    ax1.axhline(mean_acc, color="#ff7f0e", linestyle="--", linewidth=1.6, label="Mean Acc")
    ax1.axhline(worst_acc, color="#9467bd", linestyle=":", linewidth=1.6, label="Worst Acc")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left")

    title = "Case B Client Performance and Private Usage"
    if len(tail_set) > 0:
        title += " (Red = Tail Clients)"
    ax1.set_title(title)

    save_path = os.path.join(out_dir, "case_b_client_perf_private.png")
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def _plot_routing_heatmap(full_payload, out_dir):
    cids = np.asarray(full_payload.get("client_ids", []), dtype=np.int64)
    routing = np.asarray(full_payload.get("routing_matrix", []), dtype=np.float32)
    family_map = full_payload.get("family_by_client", {})

    if cids.size == 0 or routing.ndim != 2 or routing.shape[0] != cids.size:
        return None

    rows = []
    for i, cid in enumerate(cids.tolist()):
        fam = str(family_map.get(str(cid), family_map.get(cid, "unknown")))
        rows.append((fam, int(cid), i))

    rows.sort(key=lambda x: (x[0], x[1]))
    order = np.asarray([r[2] for r in rows], dtype=np.int64)
    routing_sorted = routing[order]

    labels = [str(r[1]) + " | " + str(r[0]) for r in rows]

    fig_h = max(5.0, 0.38 * routing_sorted.shape[0] + 1.6)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    im = ax.imshow(routing_sorted, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)

    ax.set_xticks(np.arange(routing_sorted.shape[1]))
    ax.set_xticklabels(["E" + str(i) for i in range(routing_sorted.shape[1])])
    ax.set_yticks(np.arange(routing_sorted.shape[0]))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Expert ID")
    ax.set_ylabel("Client ID | Family")
    ax.set_title("Case B Routing Heatmap (Grouped by Family)")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Routing Weight")

    # Draw separators between family groups for readability.
    family_sequence = [r[0] for r in rows]
    for i in range(1, len(family_sequence)):
        if family_sequence[i] != family_sequence[i - 1]:
            ax.axhline(i - 0.5, color="black", linewidth=1.1)

    for i in range(routing_sorted.shape[0]):
        for j in range(routing_sorted.shape[1]):
            val = float(routing_sorted[i, j])
            txt_color = "black" if val < 0.6 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_color)

    save_path = os.path.join(out_dir, "case_b_routing_heatmap.png")
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def _plot_reuse_gap(summary_payload, out_dir):
    metrics = summary_payload.get("metrics", {})
    same_cos = float(metrics.get("same_family_cosine_mean", 0.0))
    diff_cos = float(metrics.get("diff_family_cosine_mean", 0.0))
    same_dom = float(metrics.get("same_family_dominant_match", 0.0))
    diff_dom = float(metrics.get("diff_family_dominant_match", 0.0))

    values = [same_cos, diff_cos, same_dom, diff_dom]
    labels = [
        "Same-Family Cos",
        "Diff-Family Cos",
        "Same-Family Dominant",
        "Diff-Family Dominant",
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.9)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Case B Family Reuse Gap")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    save_path = os.path.join(out_dir, "case_b_family_reuse_gap.png")
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def main():
    parser = argparse.ArgumentParser(description="Plot Case B evaluation artifacts.")
    parser.add_argument("--case_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    case_dir = os.path.abspath(os.path.expanduser(args.case_dir))
    out_dir = (
        os.path.abspath(os.path.expanduser(args.out_dir))
        if args.out_dir is not None
        else os.path.join(case_dir, "viz_case_b")
    )
    _ensure_dir(out_dir)

    summary_path = os.path.join(case_dir, "learned_case_b_eval_summary.json")
    full_path = os.path.join(case_dir, "learned_case_b_eval_full.json")

    if not os.path.isfile(summary_path) or not os.path.isfile(full_path):
        raise FileNotFoundError(
            "Missing case B outputs. Expect files: learned_case_b_eval_summary.json and learned_case_b_eval_full.json"
        )

    summary_payload = _load_json(summary_path)
    full_payload = _load_json(full_path)

    outputs = []
    p1 = _plot_client_perf(full_payload, out_dir)
    if p1 is not None:
        outputs.append(p1)
    p2 = _plot_routing_heatmap(full_payload, out_dir)
    if p2 is not None:
        outputs.append(p2)
    p3 = _plot_reuse_gap(summary_payload, out_dir)
    if p3 is not None:
        outputs.append(p3)

    print("Saved plots:")
    for p in outputs:
        print(p)


if __name__ == "__main__":
    main()
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(v, default=0.0):
    try:
        x = float(v)
    except Exception:
        return float(default)
    if x != x:
        return float(default)
    return float(x)


def _plot_curves(rows, out_png):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    tls = [int(r["T_L"]) for r in rows]
    mean_acc = [_safe_float(r["client_mean_acc"], 0.0) for r in rows]
    worst_acc = [_safe_float(r["client_worst_acc"], 0.0) for r in rows]
    reuse_gap = [_safe_float(r["family_reuse_gap_cosine"], 0.0) for r in rows]

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
    ax1.plot(tls, mean_acc, marker="o", linewidth=2, label="client_mean_acc", color="#1f77b4")
    ax1.plot(tls, worst_acc, marker="s", linewidth=2, label="client_worst_acc", color="#d62728")
    ax1.set_xlabel("Local Training Steps (T_L)")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(axis="both", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(tls, reuse_gap, marker="^", linewidth=2, linestyle=":", label="family_reuse_gap_cosine", color="#2ca02c")
    ax2.set_ylabel("Reuse Gap")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right")
    ax1.set_title("Case B T_L Ablation")

    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run Case B ablation over local training steps T_L.")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--case_eval_dir", type=str, default="datasets/raw_data/case_b_eval")
    parser.add_argument("--archive_dir", type=str, default="logs/case_b_tl_ablation")
    parser.add_argument("--dataset", type=str, default="texas")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_clients", type=int, default=6)
    parser.add_argument("--dirichlet_alpha", type=float, default=1.0)
    parser.add_argument("--least_samples", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.003)
    parser.add_argument("--private_residual_weight", type=float, default=0.35)
    parser.add_argument("--router_entropy_weight", type=float, default=0.002)
    parser.add_argument("--router_balance_weight", type=float, default=0.02)
    parser.add_argument("--bank_blend", type=float, default=0.45)
    parser.add_argument("--tl_list", type=str, default="1,5,10,20,30,50,100")
    args = parser.parse_args()

    root = Path.cwd()
    case_eval_dir = (root / args.case_eval_dir).resolve()
    archive_dir = (root / args.archive_dir).resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)

    tl_values = [int(x.strip()) for x in str(args.tl_list).split(",") if x.strip()]
    tl_values = sorted(list(dict.fromkeys(tl_values)))

    rows = []
    for tl in tl_values:
        tag = f"tl_{tl:03d}"
        run_dir = archive_dir / tag
        run_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            args.python,
            "main.py",
            "--dataset", args.dataset,
            "--fed_algorithm", "OneShotFGL_MoE",
            "--num_rounds", "1",
            "--seed", str(args.seed),
            "--plot_client_label_hist", "0",
            "--case_eval_dir", str(case_eval_dir),
            "--num_clients", str(args.num_clients),
            "--T_L", str(tl),
            "--dirichlet_alpha", str(args.dirichlet_alpha),
            "--least_samples", str(args.least_samples),
            "--learning_rate", str(args.learning_rate),
            "--private_residual_weight", str(args.private_residual_weight),
            "--router_entropy_weight", str(args.router_entropy_weight),
            "--router_balance_weight", str(args.router_balance_weight),
            "--bank_blend", str(args.bank_blend),
        ]

        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        duration = time.time() - started

        (run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
        (run_dir / "stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
        (run_dir / "stderr.txt").write_text(proc.stderr or "", encoding="utf-8")

        summary_src = case_eval_dir / "learned_case_b_eval_summary.json"
        row = {
            "T_L": int(tl),
            "returncode": int(proc.returncode),
            "seconds": round(duration, 2),
            "client_mean_acc": -1.0,
            "client_worst_acc": -1.0,
            "tail_mean_acc": -1.0,
            "head_mean_acc": -1.0,
            "tail_mean_private_usage": -1.0,
            "head_mean_private_usage": -1.0,
            "family_reuse_gap_cosine": -1.0,
            "cluster_family_purity": -1.0,
        }

        if proc.returncode == 0 and summary_src.exists():
            payload = _load_json(summary_src)
            metrics = payload.get("metrics", {})
            row.update(
                {
                    "client_mean_acc": _safe_float(metrics.get("client_mean_acc", -1.0), -1.0),
                    "client_worst_acc": _safe_float(metrics.get("client_worst_acc", -1.0), -1.0),
                    "tail_mean_acc": _safe_float(metrics.get("tail_mean_acc", -1.0), -1.0),
                    "head_mean_acc": _safe_float(metrics.get("head_mean_acc", -1.0), -1.0),
                    "tail_mean_private_usage": _safe_float(metrics.get("tail_mean_private_usage", -1.0), -1.0),
                    "head_mean_private_usage": _safe_float(metrics.get("head_mean_private_usage", -1.0), -1.0),
                    "family_reuse_gap_cosine": _safe_float(metrics.get("family_reuse_gap_cosine", -1.0), -1.0),
                    "cluster_family_purity": _safe_float(metrics.get("cluster_family_purity", -1.0), -1.0),
                }
            )
            shutil.copy2(summary_src, run_dir / "learned_case_b_eval_summary.json")
            full_src = case_eval_dir / "learned_case_b_eval_full.json"
            if full_src.exists():
                shutil.copy2(full_src, run_dir / "learned_case_b_eval_full.json")

        rows.append(row)

    rows_sorted = sorted(rows, key=lambda x: x["T_L"])

    csv_path = archive_dir / "tl_ablation.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = [
            "T_L", "returncode", "seconds", "client_mean_acc", "client_worst_acc",
            "tail_mean_acc", "head_mean_acc", "tail_mean_private_usage",
            "head_mean_private_usage", "family_reuse_gap_cosine", "cluster_family_purity",
        ]
        writer.writerow(header)
        for r in rows_sorted:
            writer.writerow([r[h] for h in header])

    json_path = archive_dir / "tl_ablation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": rows_sorted}, f, ensure_ascii=False, indent=2)

    png_path = archive_dir / "tl_ablation_curve.png"
    _plot_curves(rows_sorted, png_path)

    print("T_L ablation done.")
    print("CSV:", str(csv_path))
    print("JSON:", str(json_path))
    print("PLOT:", str(png_path))


if __name__ == "__main__":
    main()

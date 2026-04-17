import argparse
import csv
import json
import os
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


def _objective(metrics):
    mean_acc = _safe_float(metrics.get("client_mean_acc", 0.0))
    worst_acc = _safe_float(metrics.get("client_worst_acc", 0.0))
    reuse_gap = _safe_float(metrics.get("family_reuse_gap_cosine", -1.0))
    cluster_purity = _safe_float(metrics.get("cluster_family_purity", 0.0))
    tail_acc = _safe_float(metrics.get("tail_mean_acc", 0.0))
    head_acc = _safe_float(metrics.get("head_mean_acc", 0.0))
    tail_private = _safe_float(metrics.get("tail_mean_private_usage", 0.0))
    head_private = _safe_float(metrics.get("head_mean_private_usage", 0.0))

    score = 0.0
    score += 0.45 * mean_acc
    score += 0.2 * worst_acc
    score += 0.1 * cluster_purity
    score += 0.1 * max(0.0, reuse_gap)
    score += 0.1 * max(0.0, tail_acc - head_acc)
    score += 0.05 * max(0.0, tail_private - head_private)
    return float(score)


def _trial_space():
    return [
        {"num_clients": 4, "T_L": 10, "dirichlet_alpha": 1.0, "least_samples": 8, "learning_rate": 0.005, "private_residual_weight": 0.3, "router_entropy_weight": 0.003, "router_balance_weight": 0.03, "bank_blend": 0.5},
        {"num_clients": 4, "T_L": 30, "dirichlet_alpha": 1.0, "least_samples": 8, "learning_rate": 0.003, "private_residual_weight": 0.35, "router_entropy_weight": 0.003, "router_balance_weight": 0.03, "bank_blend": 0.5},
        {"num_clients": 6, "T_L": 20, "dirichlet_alpha": 1.0, "least_samples": 10, "learning_rate": 0.003, "private_residual_weight": 0.35, "router_entropy_weight": 0.002, "router_balance_weight": 0.02, "bank_blend": 0.45},
        {"num_clients": 6, "T_L": 30, "dirichlet_alpha": 0.8, "least_samples": 10, "learning_rate": 0.003, "private_residual_weight": 0.4, "router_entropy_weight": 0.002, "router_balance_weight": 0.02, "bank_blend": 0.45},
        {"num_clients": 6, "T_L": 50, "dirichlet_alpha": 1.2, "least_samples": 10, "learning_rate": 0.002, "private_residual_weight": 0.35, "router_entropy_weight": 0.0015, "router_balance_weight": 0.015, "bank_blend": 0.4},
        {"num_clients": 8, "T_L": 20, "dirichlet_alpha": 1.2, "least_samples": 10, "learning_rate": 0.0025, "private_residual_weight": 0.4, "router_entropy_weight": 0.0015, "router_balance_weight": 0.015, "bank_blend": 0.4},
        {"num_clients": 8, "T_L": 30, "dirichlet_alpha": 1.5, "least_samples": 10, "learning_rate": 0.0025, "private_residual_weight": 0.45, "router_entropy_weight": 0.0015, "router_balance_weight": 0.01, "bank_blend": 0.35},
        {"num_clients": 10, "T_L": 15, "dirichlet_alpha": 1.5, "least_samples": 10, "learning_rate": 0.0025, "private_residual_weight": 0.4, "router_entropy_weight": 0.001, "router_balance_weight": 0.01, "bank_blend": 0.35},
    ]


def main():
    parser = argparse.ArgumentParser(description="Case B hyperparameter sweep with result archiving.")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--case_eval_dir", type=str, default="datasets/raw_data/case_b_eval")
    parser.add_argument("--archive_dir", type=str, default="logs/case_b_sweep")
    parser.add_argument("--dataset", type=str, default="texas")
    parser.add_argument("--fed_algorithm", type=str, default="OneShotFGL_MoE")
    parser.add_argument("--num_rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path.cwd()
    case_eval_dir = (root / args.case_eval_dir).resolve()
    archive_dir = (root / args.archive_dir).resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)

    summary_file = archive_dir / "leaderboard.csv"
    json_file = archive_dir / "leaderboard.json"

    trials = _trial_space()
    rows = []

    for idx, cfg in enumerate(trials, start=1):
        trial_tag = f"trial_{idx:02d}"
        trial_dir = archive_dir / trial_tag
        trial_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            args.python,
            "main.py",
            "--dataset", args.dataset,
            "--fed_algorithm", args.fed_algorithm,
            "--num_rounds", str(args.num_rounds),
            "--seed", str(args.seed),
            "--plot_client_label_hist", "0",
            "--case_eval_dir", str(case_eval_dir),
        ]
        for k, v in cfg.items():
            cmd.extend([f"--{k}", str(v)])

        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        duration = time.time() - started

        (trial_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
        (trial_dir / "stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
        (trial_dir / "stderr.txt").write_text(proc.stderr or "", encoding="utf-8")

        summary_src = case_eval_dir / "learned_case_b_eval_summary.json"
        full_src = case_eval_dir / "learned_case_b_eval_full.json"
        client_src = case_eval_dir / "learned_case_b_client_metrics.csv"
        routing_src = case_eval_dir / "learned_case_b_routing_matrix.csv"

        has_result = proc.returncode == 0 and summary_src.exists()
        metrics = {}
        score = -1.0

        if has_result:
            summary_payload = _load_json(summary_src)
            metrics = summary_payload.get("metrics", {})
            score = _objective(metrics)
            shutil.copy2(summary_src, trial_dir / "learned_case_b_eval_summary.json")
            if full_src.exists():
                shutil.copy2(full_src, trial_dir / "learned_case_b_eval_full.json")
            if client_src.exists():
                shutil.copy2(client_src, trial_dir / "learned_case_b_client_metrics.csv")
            if routing_src.exists():
                shutil.copy2(routing_src, trial_dir / "learned_case_b_routing_matrix.csv")

        row = {
            "trial": trial_tag,
            "returncode": int(proc.returncode),
            "seconds": round(duration, 2),
            "score": score,
            "config": cfg,
            "client_mean_acc": _safe_float(metrics.get("client_mean_acc", -1.0), -1.0),
            "client_worst_acc": _safe_float(metrics.get("client_worst_acc", -1.0), -1.0),
            "tail_mean_acc": _safe_float(metrics.get("tail_mean_acc", -1.0), -1.0),
            "head_mean_acc": _safe_float(metrics.get("head_mean_acc", -1.0), -1.0),
            "tail_mean_private_usage": _safe_float(metrics.get("tail_mean_private_usage", -1.0), -1.0),
            "head_mean_private_usage": _safe_float(metrics.get("head_mean_private_usage", -1.0), -1.0),
            "family_reuse_gap_cosine": _safe_float(metrics.get("family_reuse_gap_cosine", -1.0), -1.0),
            "cluster_family_purity": _safe_float(metrics.get("cluster_family_purity", -1.0), -1.0),
        }
        rows.append(row)

    rows_sorted = sorted(rows, key=lambda x: x["score"], reverse=True)

    with open(summary_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = [
            "trial", "returncode", "seconds", "score",
            "client_mean_acc", "client_worst_acc", "tail_mean_acc", "head_mean_acc",
            "tail_mean_private_usage", "head_mean_private_usage",
            "family_reuse_gap_cosine", "cluster_family_purity", "config",
        ]
        writer.writerow(header)
        for r in rows_sorted:
            writer.writerow([
                r["trial"], r["returncode"], r["seconds"], f"{r['score']:.6f}",
                r["client_mean_acc"], r["client_worst_acc"], r["tail_mean_acc"], r["head_mean_acc"],
                r["tail_mean_private_usage"], r["head_mean_private_usage"],
                r["family_reuse_gap_cosine"], r["cluster_family_purity"], json.dumps(r["config"], ensure_ascii=False),
            ])

    payload = {"trials": rows_sorted, "best": rows_sorted[0] if rows_sorted else None}
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("Sweep done.")
    print("Leaderboard CSV:", str(summary_file))
    print("Leaderboard JSON:", str(json_file))
    if rows_sorted:
        print("Best trial:", rows_sorted[0]["trial"])
        print("Best score:", f"{rows_sorted[0]['score']:.6f}")
        print("Best config:", json.dumps(rows_sorted[0]["config"], ensure_ascii=False))


if __name__ == "__main__":
    main()

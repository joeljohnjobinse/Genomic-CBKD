"""
Runs the full comparison matrix: {method} x {compression preset} x {seed},
using a single already-trained teacher per seed. Aggregates results into a
CSV and produces the two headline figures:

  figures/rare_recall_vs_compression.png   (Fig. 1 in the protocol)
  figures/tradeoff_recall_vs_params.png    (Fig. 2 in the protocol)

Usage:
    python -m experiments.run_compression_sweep --data data/processed/dataset.parquet \
        --config configs/default.yaml --out-dir results/
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs (useful for quick smoke tests)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    epochs = args.epochs or cfg["training"]["epochs"]
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for seed in cfg["seeds"]:
        teacher_out = f"{args.out_dir}/teacher_seed{seed}.json"
        teacher_ckpt = teacher_out.replace(".json", ".pt")
        if not os.path.exists(teacher_ckpt):
            run([sys.executable, "-m", "experiments.train", "--data", args.data,
                 "--method", "teacher", "--seed", str(seed), "--epochs", str(epochs),
                 "--out", teacher_out])
        teacher_result = json.load(open(teacher_out))
        rows.append({"method": "teacher", "preset": "1x", "seed": seed,
                      **{f"test_{k}": v for k, v in teacher_result["test"].items()}})

        for preset in cfg["compression_presets"]:
            for method in cfg["methods"]:
                out_json = f"{args.out_dir}/{method}_{preset}_seed{seed}.json"
                if not os.path.exists(out_json):
                    run([sys.executable, "-m", "experiments.train", "--data", args.data,
                         "--method", method, "--preset", preset, "--seed", str(seed),
                         "--epochs", str(epochs), "--teacher-ckpt", teacher_ckpt,
                         "--out", out_json])
                result = json.load(open(out_json))
                rows.append({"method": method, "preset": preset, "seed": seed,
                              "compression_ratio": result["compression_ratio"],
                              "n_params": result["n_params"],
                              **{f"test_{k}": v for k, v in result["test"].items()}})

    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out_dir}/sweep_results.csv", index=False)
    print(f"Wrote {args.out_dir}/sweep_results.csv ({len(df)} rows)")

    make_figures(df, args.out_dir)


def make_figures(df: pd.DataFrame, out_dir: str):
    os.makedirs("figures", exist_ok=True)
    agg = df.groupby(["method", "preset"])["test_rare_pathogenic_recall"].agg(["mean", "std"]).reset_index()

    # Fig 1: rare recall vs compression ratio, one line per method
    fig, ax = plt.subplots(figsize=(7, 5))
    preset_order = ["2x", "4x", "8x", "16x"]
    for method in df["method"].unique():
        if method == "teacher":
            continue
        sub = agg[agg["method"] == method].set_index("preset").reindex(preset_order)
        ax.errorbar(preset_order, sub["mean"], yerr=sub["std"], marker="o", label=method, capsize=3)
    teacher_recall = df[df["method"] == "teacher"]["test_rare_pathogenic_recall"].mean()
    ax.axhline(teacher_recall, color="black", linestyle="--", label="teacher (uncompressed)")
    ax.set_xlabel("Compression ratio (target)")
    ax.set_ylabel("Rare-pathogenic recall")
    ax.set_title("Rare-pathogenic recall vs. compression")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/../figures/rare_recall_vs_compression.png"
                if not out_dir.endswith("figures") else f"{out_dir}/rare_recall_vs_compression.png", dpi=150)
    fig.savefig("figures/rare_recall_vs_compression.png", dpi=150)
    plt.close(fig)

    # Fig 2: recall vs actual param count (trade-off frontier)
    fig, ax = plt.subplots(figsize=(7, 5))
    for method in df["method"].unique():
        sub = df[df["method"] == method]
        ax.scatter(sub["n_params"], sub["test_rare_pathogenic_recall"], label=method, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Rare-pathogenic recall")
    ax.set_title("Efficiency / rare-recall trade-off")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/tradeoff_recall_vs_params.png", dpi=150)
    plt.close(fig)
    print("Saved figures/rare_recall_vs_compression.png and figures/tradeoff_recall_vs_params.png")


if __name__ == "__main__":
    main()

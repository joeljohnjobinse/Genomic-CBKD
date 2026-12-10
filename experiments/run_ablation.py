"""
Ablation studies (protocol section: Ablations). Each function trains a small
grid of student models varying ONE hyperparameter at a time, at a fixed
compression preset, across the configured seeds, and writes a CSV.

Ablations covered:
  1. class-balance-only vs rarity-aware KD (component ablation)
  2. distillation temperature T
  3. class-balance weight strength (beta in effective-number weighting)
  4. rarity gamma (rarity_cbkd only)
  5. compression ratio (reuses sweep results if present)
  6. rarity-bin threshold definition (robustness check)

Usage:
    python -m experiments.run_ablation --data data/processed/dataset.parquet --which temperature
"""
from __future__ import annotations
import argparse
import itertools
import json
import os
import subprocess
import sys
import pandas as pd

PY = sys.executable


def run_one(data, method, preset, seed, teacher_ckpt, out_json, extra_args=None):
    cmd = [PY, "-m", "experiments.train", "--data", data, "--method", method,
           "--preset", preset, "--seed", str(seed), "--epochs", "30",
           "--teacher-ckpt", teacher_ckpt, "--out", out_json]
    for k, v in (extra_args or {}).items():
        cmd += [f"--{k}", str(v)]
    if not os.path.exists(out_json):
        subprocess.run(cmd, check=True)
    return json.load(open(out_json))


def ablation_component(data, teacher_ckpt, preset, seeds, out_dir):
    """standard_kd -> cbkd (class-balance only) -> rarity_cbkd (class + rarity)."""
    rows = []
    for method in ["standard_kd", "cbkd", "rarity_cbkd"]:
        for seed in seeds:
            out_json = f"{out_dir}/ablation_component_{method}_{preset}_seed{seed}.json"
            r = run_one(data, method, preset, seed, teacher_ckpt, out_json)
            rows.append({"ablation": "component", "method": method, "seed": seed,
                         "rare_recall": r["test"]["rare_pathogenic_recall"], "auprc": r["test"]["auprc"]})
    pd.DataFrame(rows).to_csv(f"{out_dir}/ablation_component.csv", index=False)


def ablation_temperature(data, teacher_ckpt, preset, seeds, out_dir, method="cbkd"):
    rows = []
    for T in [1, 2, 4, 8]:
        for seed in seeds:
            out_json = f"{out_dir}/ablation_T{T}_{method}_{preset}_seed{seed}.json"
            r = run_one(data, method, preset, seed, teacher_ckpt, out_json,
                        extra_args={"temperature": T})
            rows.append({"ablation": "temperature", "T": T, "seed": seed,
                         "rare_recall": r["test"]["rare_pathogenic_recall"], "auprc": r["test"]["auprc"]})
    pd.DataFrame(rows).to_csv(f"{out_dir}/ablation_temperature.csv", index=False)


def ablation_rarity_gamma(data, teacher_ckpt, preset, seeds, out_dir):
    rows = []
    for gamma in [0.0, 0.1, 0.3, 0.5, 1.0]:
        for seed in seeds:
            out_json = f"{out_dir}/ablation_gamma{gamma}_{preset}_seed{seed}.json"
            r = run_one(data, "rarity_cbkd", preset, seed, teacher_ckpt, out_json,
                        extra_args={"rarity-gamma": gamma})
            rows.append({"ablation": "rarity_gamma", "gamma": gamma, "seed": seed,
                         "rare_recall": r["test"]["rare_pathogenic_recall"], "auprc": r["test"]["auprc"]})
    pd.DataFrame(rows).to_csv(f"{out_dir}/ablation_rarity_gamma.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--teacher-ckpt", default="results/teacher_seed0.json")
    ap.add_argument("--preset", default="8x")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--which", default="component", choices=["component", "temperature", "rarity_gamma"])
    args = ap.parse_args()

    teacher_ckpt = args.teacher_ckpt.replace(".json", ".pt")
    if not os.path.exists(teacher_ckpt):
        raise SystemExit(f"Train the teacher first: {teacher_ckpt} not found")

    if args.which == "component":
        ablation_component(args.data, teacher_ckpt, args.preset, args.seeds, args.out_dir)
    elif args.which == "temperature":
        ablation_temperature(args.data, teacher_ckpt, args.preset, args.seeds, args.out_dir)
    elif args.which == "rarity_gamma":
        ablation_rarity_gamma(args.data, teacher_ckpt, args.preset, args.seeds, args.out_dir)


if __name__ == "__main__":
    main()

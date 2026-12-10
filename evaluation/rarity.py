"""Rarity-stratified evaluation: metrics computed separately per allele-
frequency bin, plus the Rare Recall Retention (RRR) summary metric."""
from __future__ import annotations
import pandas as pd
import numpy as np
from evaluation.metrics import compute_metrics


def stratified_metrics(y_true, y_prob, rarity_bin, threshold: float = 0.5) -> pd.DataFrame:
    df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob, "rarity_bin": rarity_bin})
    rows = []
    for b, g in df.groupby("rarity_bin"):
        if g["y_true"].nunique() < 2 and g["y_true"].sum() == 0:
            # no positives in this bin -- report recall as NaN, not misleadingly 0
            rows.append({"rarity_bin": b, "n": len(g), "n_positive": 0, "recall": float("nan")})
            continue
        m = compute_metrics(g["y_true"], g["y_prob"], threshold=threshold)
        m["rarity_bin"] = b
        m["n"] = len(g)
        rows.append(m)
    return pd.DataFrame(rows).set_index("rarity_bin")


def rare_recall_retention(recall_compressed: float, recall_teacher: float) -> float:
    """RRR = recall_compressed / recall_teacher * 100.
    Always report both the raw recalls AND this ratio -- never RRR alone
    (per protocol: don't hide behind a derived metric)."""
    if recall_teacher == 0 or np.isnan(recall_teacher):
        return float("nan")
    return 100.0 * recall_compressed / recall_teacher

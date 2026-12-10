"""
Core evaluation metrics. Rare-pathogenic recall is the PRIMARY metric
(see RESEARCH_PROTOCOL.md) -- everything else is secondary/supporting.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    recall_score, precision_score, f1_score, roc_auc_score,
    average_precision_score, matthews_corrcoef, confusion_matrix,
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """y_prob: predicted probability of the positive (pathogenic) class."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred) if len(set(y_true)) > 1 else float("nan"),
        "auprc": average_precision_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
        "auroc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    out["n_positive"] = int(y_true.sum())
    out["n_total"] = int(len(y_true))
    return out


def rare_pathogenic_recall(y_true, y_prob, rarity_bin, rare_bins=("very_rare", "ultra_rare"),
                            threshold: float = 0.5) -> float:
    """Recall restricted to pathogenic variants whose rarity_bin is in
    `rare_bins`. This is the paper's headline number."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rarity_bin = np.asarray(rarity_bin)
    mask = (y_true == 1) & np.isin(rarity_bin, rare_bins)
    if mask.sum() == 0:
        return float("nan")
    y_pred = (y_prob[mask] >= threshold).astype(int)
    return float(y_pred.sum() / mask.sum())  # TP / (all rare pathogenic) since y_true==1 here

"""Statistical testing across repeated (multi-seed) runs.

Primary tool: paired comparison across seeds (same seed = same train/val
split and same teacher, different student loss) using a paired t-test /
Wilcoxon signed-rank test, plus bootstrap confidence intervals on the
metric difference. This matches Hooker et al.'s emphasis on testing
significance at the level of *repeated trainings*, not just a single run.
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def summarize(values: list[float]) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(np.nanmean(values)), "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": len(values)}


def paired_test(values_a: list[float], values_b: list[float]) -> dict:
    """values_a, values_b: same metric for method A and method B across the
    SAME set of seeds (paired). Returns paired t-test and Wilcoxon results."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    assert len(a) == len(b), "paired test requires equal-length, seed-aligned arrays"
    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        w_stat, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    return {
        "mean_diff": float(np.mean(a - b)),
        "ttest_stat": float(t_stat), "ttest_p": float(t_p),
        "wilcoxon_stat": float(w_stat), "wilcoxon_p": float(w_p),
    }


def bootstrap_ci(values: list[float], n_boot: int = 10000, ci: float = 0.95, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    boots = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def mcnemar_paired_predictions(y_true, pred_a, pred_b) -> dict:
    """McNemar's test on paired classification decisions from two models on
    the SAME test set -- use this alongside the seed-level paired test for
    a single, fixed test set comparison."""
    y_true = np.asarray(y_true); pred_a = np.asarray(pred_a); pred_b = np.asarray(pred_b)
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b01 = int(np.sum(correct_a & ~correct_b))  # a right, b wrong
    b10 = int(np.sum(~correct_a & correct_b))  # a wrong, b right
    stat, p = stats.binomtest(min(b01, b10), b01 + b10, p=0.5).statistic, \
        stats.binomtest(min(b01, b10), b01 + b10, p=0.5).pvalue if (b01 + b10) > 0 else (float("nan"), 1.0)
    return {"b01": b01, "b10": b10, "p_value": float(p) if (b01 + b10) > 0 else float("nan")}

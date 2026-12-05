"""Shared helpers: PSI/CSI, classification metrics, calibration tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

PSI_GREEN_MAX = 0.10
PSI_AMBER_MAX = 0.25


def psi_status(value: float) -> str:
    if value < PSI_GREEN_MAX:
        return "green"
    if value <= PSI_AMBER_MAX:
        return "amber"
    return "red"


def _quantile_breaks(expected: pd.Series, bins: int = 10) -> np.ndarray:
    qs = np.linspace(0, 1, bins + 1)
    breaks = expected.quantile(qs).to_numpy(dtype=float)
    # De-duplicate while keeping strictly increasing edges.
    breaks = np.unique(breaks)
    if len(breaks) <= 2:
        lo, hi = float(expected.min()), float(expected.max())
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        return np.linspace(lo, hi, bins + 1)
    return breaks


def population_stability_index(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> tuple[float, pd.DataFrame]:
    """PSI(expected || actual) with quantile bins from `expected`.

    Returns (psi_value, detail_table). Categorical series fall back to
    per-category proportions.
    """
    e = pd.Series(np.asarray(expected)).reset_index(drop=True)
    a = pd.Series(np.asarray(actual)).reset_index(drop=True)
    if e.dtype == object or str(e.dtype).startswith("category"):
        cats = pd.Index(sorted(set(e.dropna().unique()) | set(a.dropna().unique())))
        e_pct = e.value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy(float)
        a_pct = a.value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy(float)
        detail = pd.DataFrame({"bin": cats.astype(str), "expected_pct": e_pct, "actual_pct": a_pct})
    else:
        e = pd.to_numeric(e, errors="coerce").dropna()
        a = pd.to_numeric(a, errors="coerce").dropna()
        breaks = _quantile_breaks(e, bins)
        # Extend edges to capture out-of-range actuals.
        breaks[0], breaks[-1] = -np.inf, np.inf
        e_counts, _ = np.histogram(e, bins=breaks)
        a_counts, _ = np.histogram(a, bins=breaks)
        e_pct = e_counts / max(e_counts.sum(), 1)
        a_pct = a_counts / max(a_counts.sum(), 1)
        labels = [f"({breaks[i]:.3g}, {breaks[i+1]:.3g}]" for i in range(len(breaks) - 1)]
        detail = pd.DataFrame({"bin": labels, "expected_pct": e_pct, "actual_pct": a_pct})

    e_s = np.clip(detail["expected_pct"].to_numpy(float), epsilon, None)
    a_s = np.clip(detail["actual_pct"].to_numpy(float), epsilon, None)
    contrib = (a_s - e_s) * np.log(a_s / e_s)
    detail = detail.assign(contribution=contrib)
    return float(contrib.sum()), detail


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y = np.asarray(y_true)[order]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    cum1 = np.cumsum(y) / n1
    cum0 = np.cumsum(1 - y) / n0
    return float(np.max(np.abs(cum1 - cum0)))


def discrimination_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.clip(np.asarray(y_score, dtype=float), 0.0, 1.0)
    auc = roc_auc_score(y_true, y_score)
    return {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "ks": float(ks_statistic(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "mean_pd": float(y_score.mean()),
        "default_rate": float(y_true.mean()),
        "n": int(len(y_true)),
    }


def calibration_by_decile(y_true: np.ndarray, y_score: np.ndarray) -> pd.DataFrame:
    """Decile table: mean predicted PD vs observed default rate + HL-style terms."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_score, dtype=float)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), 10, labels=False, duplicates="drop") + 1
    g = df.groupby("decile", observed=True)
    out = g.agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index()
    # Hosmer-Lemeshow cell contribution (per decile).
    n = out["n"].to_numpy(float)
    p = np.clip(out["mean_pred"].to_numpy(float), 1e-9, 1 - 1e-9)
    o = (out["obs_rate"].to_numpy(float) * n)
    e = p * n
    out["hl_stat"] = (o - e) ** 2 / (n * p * (1 - p))
    return out

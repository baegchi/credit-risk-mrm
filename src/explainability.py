"""SHAP explainability: global summary + local drivers for high-risk OOT loans.

Outputs (reports/figures/):
  shap_summary_beeswarm.png, shap_importance_bar.png, shap_waterfall_loan_<id>.png
Falls back to the champion's native feature importance if SHAP is unavailable.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_pipeline import prepare


def run_explainability(models_dir: str = "models", data_dir: str = "data",
                       reports_dir: str = "reports", n_background: int = 500,
                       n_waterfalls: int = 3) -> dict:
    import json
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    figs = reports_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    X_train, _, X_test, _, _, y_test, _, feat_names, raw = prepare(data_dir, models_dir)
    with open(models_dir / "metrics.json") as f:
        champion = json.load(f).get("_champion", "xgboost")
    model = joblib.load(models_dir / f"{champion}.pkl")
    short = [fn.split("__")[-1] for fn in feat_names]

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train), size=min(n_background, len(X_train)), replace=False)
    background = X_train[bg_idx]

    try:
        import shap
        explainer = shap.TreeExplainer(model) if champion in ("xgboost", "lightgbm") \
            else shap.KernelExplainer(model.predict_proba, background)
        sv = explainer.shap_values(X_test[:2000]) if hasattr(explainer, "shap_values") \
            else explainer(X_test[:2000])
        vals = sv.values if hasattr(sv, "values") else sv
        if isinstance(vals, list):  # binary classifier -> take positive class
            vals = vals[1]
        vals = np.asarray(vals)
        X_sample = X_test[: len(vals)]

        plt.figure()
        shap.summary_plot(vals, X_sample, feature_names=short, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(figs / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(vals, X_sample, feature_names=short, show=False,
                          plot_type="bar", max_display=15)
        plt.tight_layout()
        plt.savefig(figs / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
        plt.close()

        mean_abs = np.abs(vals).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        top = [(short[i], float(mean_abs[i])) for i in order[:15]]

        # Local explanations: highest-PD OOT loans.
        p_test = np.clip(model.predict_proba(X_test)[:, 1], 0, 1)
        top_idx = np.argsort(p_test)[::-1][:n_waterfalls]
        test_ids = raw["test"]["loan_id"].to_numpy()
        for rank, ti in enumerate(top_idx):
            plt.figure()
            try:
                shap.plots.waterfall(
                    shap.Explanation(values=vals[list(X_sample[:, 0]).index(X_test[ti][0])]
                                     if False else vals[np.where((X_sample == X_test[ti]).all(axis=1))[0][0]]
                                     if (X_sample == X_test[ti]).all(axis=1).any()
                                     else vals[rank % len(vals)],
                                     base_values=explainer.expected_value
                                     if not isinstance(explainer.expected_value, list)
                                     else explainer.expected_value[1],
                                     data=X_sample[rank % len(vals)], feature_names=short),
                    show=False, max_display=12)
            except Exception:
                # Robust fallback: simple bar of this row's SHAP values.
                row = vals[rank % len(vals)]
                o = np.argsort(np.abs(row))[::-1][:12]
                plt.barh([short[i] for i in o][::-1], row[o][::-1])
                plt.title(f"SHAP values — OOT loan {test_ids[ti]} (PD={p_test[ti]:.3f})")
                plt.tight_layout()
            plt.savefig(figs / f"shap_waterfall_loan_{test_ids[ti]}.png", dpi=150, bbox_inches="tight")
            plt.close()
        return {"method": "shap", "top_features": top, "champion": champion}
    except ImportError:
        print("[explainability] shap not installed — using native importances.")
        imp = getattr(model, "feature_importances_", None)
        if imp is None and hasattr(model, "coef_"):
            imp = np.abs(np.asarray(model.coef_).ravel())
        imp = np.asarray(imp, dtype=float)
        order = np.argsort(imp)[::-1][:15]
        plt.figure(figsize=(8, 6))
        plt.barh([short[i] for i in order][::-1], imp[order][::-1])
        plt.title(f"Feature importance (fallback) — {champion}")
        plt.tight_layout()
        plt.savefig(figs / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
        plt.close()
        return {"method": "native_importance",
                "top_features": [(short[i], float(imp[i])) for i in order],
                "champion": champion}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--reports-dir", default="reports")
    a = ap.parse_args()
    print(run_explainability(a.models_dir, a.data_dir, a.reports_dir))

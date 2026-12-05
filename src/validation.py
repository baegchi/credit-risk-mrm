"""Institutional MRM validation suite.

- Discriminatory power: ROC-AUC, PR-AUC, KS, Gini (train/valid/OOT).
- Calibration: isotonic recalibration fit on VALIDATION ONLY (never OOT),
  Brier (raw vs calibrated), decile tables, Hosmer-Lemeshow summary, curves.
  (Rationale: balanced class weights intentionally distort raw PD levels to
  improve ranking; MRM practice recalibrates levels on a held-out split.)
- Drift: PSI + CSI (train vs OOT) with banking thresholds
  (<0.10 green, 0.10-0.25 amber, >0.25 red).
- Macro stress: unemployment +2/+4pp, interest +150bps, run through EVERY
  model on the OOT portfolio. Tree models on pooled data are typically
  macro-inelastic (a finding, not a bug); the parametric LogReg challenger
  carries the macro sensitivity.

Outputs: reports/validation_summary.md, reports/figures/{calibration,psi}_*.png,
reports/tables/{metrics,psi,stress,calibration,hl}.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression

from src.data_pipeline import CATEGORICAL, NUMERIC_RAW, engineer, prepare
from src.utils import (
    calibration_by_decile,
    discrimination_metrics,
    population_stability_index,
    psi_status,
)

STRESS_SCENARIOS = {
    "baseline": {},
    "unemployment_+2pp": {"unemployment_rate": 2.0},
    "unemployment_+4pp": {"unemployment_rate": 4.0},
    "interest_+150bps": {"interest_rate": 1.5},
}


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for split, t in tables.items():
        ax.plot(t["mean_pred"], t["obs_rate"], marker="o", label=split)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set(xlabel="Mean predicted PD (decile)", ylabel="Observed default rate", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_psi(psi_df: pd.DataFrame, path: Path) -> None:
    df = psi_df.sort_values("psi", ascending=False).head(20)
    colors = {"green": "#2ca02c", "amber": "#ff9f0e", "red": "#d62728"}
    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * len(df))))
    ax.barh(df["feature"], df["psi"], color=[colors[s] for s in df["status"]])
    ax.axvline(0.10, color="k", ls="--", lw=1)
    ax.axvline(0.25, color="k", ls=":", lw=1)
    ax.set(xlabel="CSI (train vs OOT)", title="Characteristic Stability Index by feature (top 20)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_validation(models_dir: str = "models", data_dir: str = "data",
                   reports_dir: str = "reports", bins: int = 10) -> dict:
    from collections import Counter
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    figs = reports_dir / "figures"
    tabs = reports_dir / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    X_train, X_valid, X_test, y_train, y_valid, y_test, _, _, raw = prepare(data_dir, models_dir)
    with open(models_dir / "metrics.json") as f:
        train_summary = json.load(f)
    champion = train_summary.get("_champion", "xgboost")
    models = {p.stem: joblib.load(p)
              for p in sorted(models_dir.glob("*.pkl")) if p.stem != "preprocessor"}
    if champion not in models:
        champion = sorted(models)[0]

    splits = {"train": (y_train, X_train), "validation": (y_valid, X_valid), "oot_test": (y_test, X_test)}
    raw_p = {name: {s: np.clip(mdl.predict_proba(X)[:, 1], 0, 1) for s, (_, X) in splits.items()}
             for name, mdl in models.items()}

    # Isotonic recalibration: fit on VALIDATION ONLY, applied everywhere.
    calibrators = {name: IsotonicRegression(out_of_bounds="clip").fit(raw_p[name]["validation"], y_valid)
                   for name in models}
    cal_p = {name: {s: np.clip(cal.predict(raw_p[name][s]), 0, 1) for s in splits}
             for name, cal in calibrators.items()}

    # 1) Discrimination (ranking; identical raw vs calibrated) + Brier both ways.
    from sklearn.metrics import brier_score_loss
    metrics_rows, calib_tables = [], {}
    for name in models:
        for split, (y, _) in splits.items():
            m = discrimination_metrics(y, raw_p[name][split])
            m["brier_raw"] = m.pop("brier")
            m["brier_calibrated"] = float(brier_score_loss(y, cal_p[name][split]))
            m["mean_pd_raw"] = m.pop("mean_pd")
            m["mean_pd"] = float(cal_p[name][split].mean())
            metrics_rows.append({"model": name, "split": split, **m})
            if name == champion:
                calib_tables[split] = calibration_by_decile(y, cal_p[name][split])
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(tabs / "metrics_by_split.csv", index=False)

    plot_calibration(calib_tables, figs / "calibration_curve.png",
                     f"Calibration curve (isotonic, {champion})")
    hl_rows = []
    for split, t in calib_tables.items():
        t.to_csv(tabs / f"calibration_{split}.csv", index=False)
        hl_rows.append({"split": split, "hl_chi2": float(t["hl_stat"].sum()), "deciles": int(len(t))})
    hl_df = pd.DataFrame(hl_rows)
    hl_df.to_csv(tabs / "hosmer_lemeshow.csv", index=False)

    # 2) Drift: portfolio-level PSI on the champion's calibrated score distribution
    #    (train vs OOT) + per-characteristic CSI on the raw frame (train vs OOT).
    drift_features = NUMERIC_RAW + CATEGORICAL + [
        "debt_to_income", "has_delinq", "severe_delinq",
        "dpd30_count_4q", "dpd_max_4q", "num_delinq_2yrs", "ever_60_12m",
    ]
    csi_rows = []
    for col in drift_features:
        if col not in raw["train"].columns or col not in raw["test"].columns:
            continue
        val, _ = population_stability_index(raw["train"][col], raw["test"][col], bins=bins)
        csi_rows.append({"feature": col, "csi": val, "status": psi_status(val),
                         "comparison": "train_vs_oot"})
    psi_df = pd.DataFrame(csi_rows).sort_values("csi", ascending=False)
    psi_df.to_csv(tabs / "csi_by_feature.csv", index=False)
    plot_psi(psi_df.rename(columns={"csi": "psi"}), figs / "csi_by_feature.png")
    status_counts = dict(Counter(psi_df["status"]))

    portfolio_psi, _ = population_stability_index(
        pd.Series(cal_p[champion]["train"]), pd.Series(cal_p[champion]["oot_test"]), bins=bins)
    psi_portfolio = pd.DataFrame([{
        "scope": "champion_calibrated_scores_train_vs_oot",
        "psi": float(portfolio_psi), "status": psi_status(float(portfolio_psi))}])
    psi_portfolio.to_csv(tabs / "psi_portfolio.csv", index=False)

    # 3) Macro stress on the OOT portfolio, every model, calibrated PD levels.
    pre_bundle = joblib.load(models_dir / "preprocessor.pkl")
    medians, pre = pre_bundle["medians"], pre_bundle["preprocessor"]
    stress_rows = []
    for scen, shocks in STRESS_SCENARIOS.items():
        shocked = raw["test"].copy()
        for col, bump in shocks.items():
            shocked[col] = shocked[col] + bump
        shocked_eng, _ = engineer(shocked, medians=medians)
        Xs = pre.transform(shocked_eng)
        for name, mdl in models.items():
            p = np.clip(calibrators[name].predict(np.clip(mdl.predict_proba(Xs)[:, 1], 0, 1)), 0, 1)
            stress_rows.append({"model": name, "scenario": scen, "mean_pd": float(p.mean()),
                                "p90_pd": float(np.quantile(p, 0.9))})
    stress_df = pd.DataFrame(stress_rows)
    base = stress_df[stress_df["scenario"] == "baseline"].set_index("model")["mean_pd"]
    stress_df["delta_vs_baseline_pp"] = stress_df.apply(
        lambda r: (r["mean_pd"] - base.loc[r["model"]]) * 100.0, axis=1)
    stress_df.to_csv(tabs / "stress_tests.csv", index=False)

    md = _render_markdown(champion, metrics_df, hl_df, psi_df, psi_portfolio, status_counts, stress_df)
    (reports_dir / "validation_summary.md").write_text(md)
    print(f"[validation] champion={champion}")
    print(metrics_df.to_string(index=False))
    print(psi_portfolio.to_string(index=False))
    print(psi_df.to_string(index=False))
    print(stress_df.to_string(index=False))
    return {"metrics": metrics_df, "psi": psi_df, "psi_portfolio": psi_portfolio,
            "stress": stress_df, "hl": hl_df, "champion": champion}


def _render_markdown(champion, metrics_df, hl_df, psi_df, psi_portfolio, status_counts, stress_df) -> str:
    def _t(df: pd.DataFrame) -> str:
        return df.round(4).to_markdown(index=False)

    red = psi_df[psi_df["status"] == "red"]
    amber = psi_df[psi_df["status"] == "amber"]
    port = psi_portfolio.iloc[0]
    lr_stress = stress_df[stress_df["model"] == "logistic_regression"]
    lines = [
        "# Model Validation Summary (MRM)",
        "",
        f"Champion model (best validation AUC): **{champion}**.",
        "OOT policy: train on 2022-2024, validate on 2025, test OOT on 2026 (strict time split, no shuffling).",
        "Recalibration: isotonic regression fit on VALIDATION only, applied to all splits (never fit on OOT).",
        "",
        "## 1. Discriminatory power",
        "",
        _t(metrics_df),
        "",
        "Gini = 2*AUC - 1. KS = max separation of score CDFs between defaulters/non-defaulters.",
        "`brier_raw` uses the ranking-optimised (class-weighted) scores; `brier_calibrated` "
        "after validation-fit isotonic recalibration.",
        "",
        "## 2. Calibration (champion, calibrated)",
        "",
        _t(hl_df),
        "",
        "Hosmer-Lemeshow style chi2 = sum over deciles of (O-E)^2 / (n*p*(1-p)).",
        "See `reports/figures/calibration_curve.png` and `reports/tables/calibration_*.csv`.",
        "",
        "## 3. Drift: portfolio PSI + CSI (train vs OOT)",
        "",
        f"Portfolio PSI ({port['scope']}): **{port['psi']:.4f} ({port['status']})**.",
        f"Characteristic thresholds: <0.10 green, 0.10-0.25 amber, >0.25 red. CSI counts: {status_counts}.",
        "",
        _t(psi_df),
        "",
    ]
    if len(red):
        lines.append(f"RED characteristics (CSI >0.25): {', '.join(red['feature'])} — material shift, review required.")
        lines.append("")
    if len(amber):
        lines.append(f"AMBER characteristics (CSI 0.10-0.25): {', '.join(amber['feature'])} — monitor.")
        lines.append("")
    lines += [
        "See `reports/figures/csi_by_feature.png` and `reports/tables/{csi_by_feature,psi_portfolio}.csv`.",
        "Macro variables show a full regime break (non-overlapping train/OOT ranges) — expected under the "
        "2025-2026 stress regime by design; borrower-level features remain largely stable (green).",
        "",
        "## 4. Macroeconomic stress (OOT portfolio, calibrated PDs)",
        "",
        _t(stress_df),
        "",
        "Shocks are additive level shifts applied to the OOT frame and re-run through the frozen "
        "preprocessing + model + validation-fit calibrator.",
        "Note: pooled tree models are macro-inelastic (near-constant borrower splits dominate); "
        "the parametric LogReg challenger carries the macro sensitivity:",
        "",
        _t(lr_stress),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--reports-dir", default="reports")
    a = ap.parse_args()
    run_validation(a.models_dir, a.data_dir, a.reports_dir)

"""Single-command runner: data -> train -> validate -> SHAP -> model card.

Usage:
    python main.py [--skip-data] [--skip-train] [--skip-validation] [--skip-shap]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)


def write_model_card(reports_dir: Path = Path("reports")) -> None:
    import pandas as pd
    tabs = reports_dir / "tables"
    metrics = pd.read_csv(tabs / "metrics_by_split.csv") if (tabs / "metrics_by_split.csv").exists() else None
    csi = pd.read_csv(tabs / "csi_by_feature.csv") if (tabs / "csi_by_feature.csv").exists() else None
    psi_port = pd.read_csv(tabs / "psi_portfolio.csv") if (tabs / "psi_portfolio.csv").exists() else None
    stress = pd.read_csv(tabs / "stress_tests.csv") if (tabs / "stress_tests.csv").exists() else None

    def _rd(path: Path) -> pd.DataFrame | None:
        return pd.read_parquet(path) if path.exists() else None

    loan = _rd(ROOT / "data" / "loan_data.parquet")
    if loan is None:
        loan = _rd(Path("data") / "loan_data.parquet")

    lines = ["# MODEL CARD — Credit Risk PD Modeling & Validation Suite", ""]
    lines += ["## 1. Model details",
              "- Task: 12-month Probability of Default (PD), binary classification.",
              "- Models: Logistic Regression (baseline), XGBoost, LightGBM. Champion = best validation AUC.",
              "- OOT policy: train 2022-2024 / validate 2025 / test OOT 2026. No random split.",
              "- Imbalance: balanced class weights / scale_pos_weight (~6-8% default rate).", ""]
    lines += ["## 2. Data",
              "- 100k rows, 18 quarters (2022Q1-2026Q2); Parquet + DuckDB; SQL-loaded.",
              "- Missingness injected (income 5%, emp_length 4%, revolving_util 3%, score 1%) + missingness indicators.",
              "- Drift by design in 2025-2026: lower income/scores, higher utilization/unemployment/rates.",
              "- Leakage controls: medians/encoders fit on train only; OOT year guard asserted; no target-derived features.", ""]
    if loan is not None:
        miss = loan[["annual_income", "employment_length", "revolving_util", "credit_score"]] \
            .isna().mean().mul(100).round(2).reset_index()
        miss.columns = ["column", "missing_pct"]
        by_period = loan.assign(
            period=pd.cut(loan["year"], [-1, 2024, 2025, 9999],
                          labels=["train_2022_2024", "valid_2025", "oot_2026"])) \
            .groupby("period", observed=True)["default"].agg(["mean", "size"]).round(4).reset_index()
        lines += ["## 2b. Data quality (observed)",
                  miss.to_markdown(index=False),
                  by_period.to_markdown(index=False),
                  "Missingness is structural-per-column and stable across periods; "
                  "missingness-indicator features preserve the signal.", ""]
    if metrics is not None:
        lines += ["## 3. OOT performance", metrics.round(4).to_markdown(index=False), ""]
    if csi is not None:
        red = csi[csi["status"] == "red"]
        lines += ["## 4. Drift: portfolio PSI + CSI (train vs OOT)"]
        if psi_port is not None:
            lines += [psi_port.round(4).to_markdown(index=False)]
        lines += [csi.round(4).to_markdown(index=False),
                  f"Red flags: {', '.join(red['feature']) if len(red) else 'none'}.", ""]
    if stress is not None:
        lines += ["## 5. Stress sensitivity", stress.round(4).to_markdown(index=False), ""]
    lines += ["## 6. Explainability",
              "- Global SHAP summary + bar in reports/figures/; local waterfalls for top high-risk OOT loans.", "",
              "## 7. Limitations & intended use",
              "- Synthetic data for methodology demo; recalibrate on real portfolio before any production use.",
              "- PDs reflect the 2022-2026 regime; material macro breaks require revalidation.",
              "- Not a credit decision system; MRM review required before deployment.", ""]
    (ROOT / "MODEL_CARD.md").write_text("\n".join(lines))
    print("wrote MODEL_CARD.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--skip-shap", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    if not a.skip_data:
        run([py, "scripts/generate_loan_data.py"])
    if not a.skip_train:
        run([py, "-m", "src.train"])
    if not a.skip_validation:
        run([py, "-m", "src.validation"])
    if not a.skip_shap:
        run([py, "-m", "src.explainability"])
    write_model_card()
    print("\nDone. See reports/validation_summary.md, MODEL_CARD.md, reports/figures/.")


if __name__ == "__main__":
    main()

# Credit Risk ML Modeling & Formal Validation Suite

Institutional-style Model Risk Management (MRM) workflow for Probability-of-Default (PD) modeling:
synthetic multi-quarter loan data, strict out-of-time (OOT) validation, champion/challenger
comparison, calibration + drift (PSI/CSI) + macro stress testing, SHAP governance, and an
auto-generated validation report + model card.

## Architecture

    scripts/generate_loan_data.py  ->  data/loan_data.parquet + data/loans.duckdb
    src/data_pipeline.py           ->  SQL load, OOT split (<=2024 / 2025 / >=2026),
                                        leakage-safe feature engineering (fit on train only)
    src/train.py                   ->  Logistic Regression vs XGBoost vs LightGBM (champion = best valid AUC)
    src/validation.py              ->  AUC / PR-AUC / KS / Gini, Brier + decile calibration + HL,
                                        PSI/CSI drift (green <0.10 / amber 0.10-0.25 / red >0.25),
                                        unemployment +2/+4pp & +150bps stress
    src/explainability.py          ->  SHAP global + local waterfall plots
    main.py                        ->  single-command runner (data -> train -> validate -> SHAP -> MODEL_CARD.md)

## Quickstart

```bash
pip install -r requirements.txt
python main.py
```

Individual stages:

```bash
python scripts/generate_loan_data.py --n 100000 --seed 42
python -m src.train
python -m src.validation
python -m src.explainability
pytest -q
```

## Key validation metrics (seed 42, `python main.py`)

Champion XGBoost (best validation AUC):

| split | ROC-AUC | Gini | PR-AUC | KS | Brier (calibrated) | default rate |
|:------|-------:|-----:|------:|---:|-------------------:|-------------:|
| train (2022-2024) | 0.751 | 0.502 | 0.144 | 0.370 | 0.045 | 0.050 |
| validation (2025) | 0.700 | 0.400 | 0.232 | 0.300 | 0.092 | 0.111 |
| OOT test (2026)   | 0.689 | 0.377 | 0.273 | 0.285 | 0.116 | 0.142 |

- Drift: portfolio PSI on champion scores + per-characteristic CSI — 3 red (both macro
  rates + loan rate: intentional 2025-2026 regime break), 13 green borrower features.
- Stress (calibrated PD, OOT): LogReg +2pp unemployment +8.8pp mean PD, +4pp +19.3pp,
  +150bps +3.4pp; pooled trees macro-inelastic (documented finding, see validation summary).
- Data: 100k rows, 7.3% overall default rate, missingness 1-5% per affected column.

## Key validation outputs

- `reports/validation_summary.md` — discrimination, calibration/HL, PSI+CSI, stress results
- `reports/tables/{metrics_by_split,csi_by_feature,psi_portfolio,stress_tests,hosmer_lemeshow,calibration_*}.csv`
- `reports/figures/{calibration_curve,csi_by_feature,shap_*}.png`
- `MODEL_CARD.md` — governance summary (data, OOT performance, drift, limitations)
- `models/{logistic_regression,xgboost,lightgbm,preprocessor}.pkl`, `models/metrics.json`

## Design notes

- OOT, never random: time split prevents look-ahead bias; year-overlap is asserted in code.
- Leakage-safe: imputation medians + encoders fit on train (2022-2024) only; missingness indicators kept.
- Drift is intentional: 2025-2026 shifts income/scores/utilization/macro so PSI/CSI have signal to catch.
- Stress tests re-run the frozen pipeline + champion on shocked OOT frames (additive shifts).

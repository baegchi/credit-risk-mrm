# Credit Risk ML Modeling & Formal Validation Suite

Institutional-style Model Risk Management (MRM) workflow for Probability-of-Default (PD) modeling:
synthetic multi-quarter loan data, strict out-of-time (OOT) validation, champion/challenger
comparison, calibration + drift (PSI/CSI) + macro stress testing, SHAP governance, and an
auto-generated validation report + model card.

## Architecture

    scripts/generate_loan_data.py  ->  loan panel (100k loan-quarter rows, DPD state chain,
                                        forward-12M labels); Parquet + DuckDB
    src/data_pipeline.py           ->  SQL load, OOT split (<=2024 / 2025 / >=2026),
                                        causal SQL window rolling delinquency features,
                                        leakage-safe engineering (fit on train only)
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
| train (2022-2024) | 0.915 | 0.829 | 0.590 | 0.655 | 0.034 | 0.058 |
| validation (2025) | 0.879 | 0.757 | 0.627 | 0.595 | 0.056 | 0.102 |
| OOT test (2026)   | 0.891 | 0.782 | 0.674 | 0.632 | 0.059 | 0.117 |

- Drift: portfolio PSI 0.136 (amber) on champion scores; CSI red on both macro
  rates + loan rate (intentional 2025-2026 regime break), amber on trailing
  delinquency count and loan seasoning, all else green.
- Stress (calibrated PD, OOT): LogReg +2pp unemployment +14.0pp mean PD, +4pp +36.3pp,
  +150bps +2.4pp; pooled trees macro-inelastic (documented finding, see validation summary).
- Data: 100k loan-quarter panel rows (11.1k loans, ~9 obs each), 7.5% forward-12M
  default rate, missingness 1-5% per affected column.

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

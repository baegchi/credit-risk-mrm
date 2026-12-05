# MODEL CARD — Credit Risk PD Modeling & Validation Suite

## 1. Model details
- Task: 12-month Probability of Default (PD), binary classification.
- Models: Logistic Regression (baseline), XGBoost, LightGBM. Champion = best validation AUC.
- OOT policy: train 2022-2024 / validate 2025 / test OOT 2026. No random split.
- Imbalance: balanced class weights / scale_pos_weight (~6-8% default rate).

## 2. Data
- 100k rows, 18 quarters (2022Q1-2026Q2); Parquet + DuckDB; SQL-loaded.
- Missingness injected (income 5%, emp_length 4%, revolving_util 3%, score 1%) + missingness indicators.
- Drift by design in 2025-2026: lower income/scores, higher utilization/unemployment/rates.
- Leakage controls: medians/encoders fit on train only; OOT year guard asserted; no target-derived features.

## 2b. Data quality (observed)
| column            |   missing_pct |
|:------------------|--------------:|
| annual_income     |          5.36 |
| employment_length |          4.07 |
| revolving_util    |          2.99 |
| credit_score      |          0.94 |
| period          |   mean |   size |
|:----------------|-------:|-------:|
| train_2022_2024 | 0.0576 |  65220 |
| valid_2025      | 0.102  |  23823 |
| oot_2026        | 0.117  |  10957 |
Missingness is structural-per-column and stable across periods; missingness-indicator features preserve the signal.

## 3. OOT performance
| model               | split      |   roc_auc |   gini |   pr_auc |     ks |   default_rate |     n |   brier_raw |   brier_calibrated |   mean_pd_raw |   mean_pd |
|:--------------------|:-----------|----------:|-------:|---------:|-------:|---------------:|------:|------------:|-------------------:|--------------:|----------:|
| lightgbm            | train      |    0.942  | 0.8841 |   0.6447 | 0.7189 |         0.0576 | 65220 |      0.0947 |             0.032  |        0.2605 |    0.0724 |
| lightgbm            | validation |    0.8766 | 0.7531 |   0.627  | 0.5799 |         0.102  | 23823 |      0.129  |             0.0561 |        0.3235 |    0.102  |
| lightgbm            | oot_test   |    0.8882 | 0.7765 |   0.6661 | 0.6242 |         0.117  | 10957 |      0.1337 |             0.0597 |        0.3422 |    0.1165 |
| logistic_regression | train      |    0.8788 | 0.7576 |   0.5329 | 0.5932 |         0.0576 | 65220 |      0.1167 |             0.0368 |        0.3031 |    0.0436 |
| logistic_regression | validation |    0.8685 | 0.737  |   0.6071 | 0.5882 |         0.102  | 23823 |      0.2494 |             0.0581 |        0.507  |    0.102  |
| logistic_regression | oot_test   |    0.8835 | 0.767  |   0.6671 | 0.6245 |         0.117  | 10957 |      0.3341 |             0.0617 |        0.6104 |    0.1467 |
| xgboost             | train      |    0.9146 | 0.8293 |   0.5903 | 0.6547 |         0.0576 | 65220 |      0.1073 |             0.034  |        0.2825 |    0.0698 |
| xgboost             | validation |    0.8786 | 0.7571 |   0.6271 | 0.5951 |         0.102  | 23823 |      0.1415 |             0.056  |        0.3533 |    0.102  |
| xgboost             | oot_test   |    0.8912 | 0.7824 |   0.6741 | 0.6323 |         0.117  | 10957 |      0.1453 |             0.0586 |        0.3712 |    0.1173 |

## 4. Drift: portfolio PSI + CSI (train vs OOT)
| scope                                   |    psi | status   |
|:----------------------------------------|-------:|:---------|
| champion_calibrated_scores_train_vs_oot | 0.1355 | amber    |
| feature            |     csi | status   | comparison   |
|:-------------------|--------:|:---------|:-------------|
| unemployment_rate  | 12.428  | red      | train_vs_oot |
| interest_rate      | 12.4087 | red      | train_vs_oot |
| loan_interest_rate |  0.9167 | red      | train_vs_oot |
| dpd30_count_4q     |  0.1302 | amber    | train_vs_oot |
| months_on_book     |  0.1073 | amber    | train_vs_oot |
| dpd                |  0.0482 | green    | train_vs_oot |
| dpd_max_4q         |  0.0193 | green    | train_vs_oot |
| loan_term          |  0.0159 | green    | train_vs_oot |
| ever_60_12m        |  0.0158 | green    | train_vs_oot |
| severe_delinq      |  0.0158 | green    | train_vs_oot |
| has_delinq         |  0.0141 | green    | train_vs_oot |
| credit_score       |  0.0105 | green    | train_vs_oot |
| revolving_util     |  0.0052 | green    | train_vs_oot |
| loan_amount        |  0.0041 | green    | train_vs_oot |
| num_delinq_2yrs    |  0.0038 | green    | train_vs_oot |
| age                |  0.0032 | green    | train_vs_oot |
| num_open_accounts  |  0.0018 | green    | train_vs_oot |
| debt_to_income     |  0.0017 | green    | train_vs_oot |
| employment_length  |  0.0012 | green    | train_vs_oot |
| annual_income      |  0.0008 | green    | train_vs_oot |
| home_ownership     |  0.0005 | green    | train_vs_oot |
| purpose            |  0.0003 | green    | train_vs_oot |
Red flags: unemployment_rate, interest_rate, loan_interest_rate.

## 5. Stress sensitivity
| model               | scenario          |   mean_pd |   p90_pd |   delta_vs_baseline_pp |
|:--------------------|:------------------|----------:|---------:|-----------------------:|
| lightgbm            | baseline          |    0.1168 |   0.3148 |                 0      |
| logistic_regression | baseline          |    0.1472 |   0.4724 |                 0      |
| xgboost             | baseline          |    0.1173 |   0.3636 |                 0      |
| lightgbm            | unemployment_+2pp |    0.1168 |   0.3148 |                -0      |
| logistic_regression | unemployment_+2pp |    0.2868 |   0.7597 |                13.9655 |
| xgboost             | unemployment_+2pp |    0.1173 |   0.3636 |                 0      |
| lightgbm            | unemployment_+4pp |    0.1168 |   0.3148 |                 0      |
| logistic_regression | unemployment_+4pp |    0.5101 |   0.92   |                36.2918 |
| xgboost             | unemployment_+4pp |    0.1173 |   0.3636 |                 0      |
| lightgbm            | interest_+150bps  |    0.1168 |   0.3148 |                 0      |
| logistic_regression | interest_+150bps  |    0.1711 |   0.5098 |                 2.3889 |
| xgboost             | interest_+150bps  |    0.1173 |   0.3636 |                 0      |

## 6. Explainability
- Global SHAP summary + bar in reports/figures/; local waterfalls for top high-risk OOT loans.

## 7. Limitations & intended use
- Synthetic data for methodology demo; recalibrate on real portfolio before any production use.
- PDs reflect the 2022-2026 regime; material macro breaks require revalidation.
- Not a credit decision system; MRM review required before deployment.

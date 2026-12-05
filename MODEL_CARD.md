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
| annual_income     |          5.09 |
| employment_length |          4.03 |
| revolving_util    |          3.07 |
| credit_score      |          1.07 |
| period          |   mean |   size |
|:----------------|-------:|-------:|
| train_2022_2024 | 0.0495 |  66660 |
| valid_2025      | 0.1105 |  22220 |
| oot_2026        | 0.1421 |  11120 |
Missingness is structural-per-column and stable across periods; missingness-indicator features preserve the signal.

## 3. OOT performance
| model               | split      |   roc_auc |   gini |   pr_auc |     ks |   default_rate |     n |   brier_raw |   brier_calibrated |   mean_pd_raw |   mean_pd |
|:--------------------|:-----------|----------:|-------:|---------:|-------:|---------------:|------:|------------:|-------------------:|--------------:|----------:|
| lightgbm            | train      |    0.6901 | 0.3802 |   0.0984 | 0.286  |         0.0495 | 66660 |      0.2473 |             0.0476 |        0.4975 |    0.087  |
| lightgbm            | validation |    0.6636 | 0.3273 |   0.179  | 0.2497 |         0.1105 | 22220 |      0.2503 |             0.0947 |        0.5014 |    0.1105 |
| lightgbm            | oot_test   |    0.6604 | 0.3209 |   0.2243 | 0.2433 |         0.1421 | 11120 |      0.2501 |             0.1178 |        0.5016 |    0.1111 |
| logistic_regression | train      |    0.7041 | 0.4083 |   0.1106 | 0.3053 |         0.0495 | 66660 |      0.219  |             0.0459 |        0.4439 |    0.0409 |
| logistic_regression | validation |    0.6999 | 0.3998 |   0.2263 | 0.2935 |         0.1105 | 22220 |      0.4046 |             0.0926 |        0.663  |    0.1105 |
| logistic_regression | oot_test   |    0.6855 | 0.371  |   0.2605 | 0.281  |         0.1421 | 11120 |      0.451  |             0.1153 |        0.7183 |    0.1391 |
| xgboost             | train      |    0.751  | 0.502  |   0.1445 | 0.3703 |         0.0495 | 66660 |      0.2052 |             0.045  |        0.4258 |    0.0614 |
| xgboost             | validation |    0.7001 | 0.4001 |   0.2316 | 0.3004 |         0.1105 | 22220 |      0.3146 |             0.0924 |        0.5725 |    0.1105 |
| xgboost             | oot_test   |    0.6887 | 0.3775 |   0.2729 | 0.2855 |         0.1421 | 11120 |      0.3076 |             0.1157 |        0.5741 |    0.1109 |

## 4. Drift: portfolio PSI + CSI (train vs OOT)
| scope                                   |    psi | status   |
|:----------------------------------------|-------:|:---------|
| champion_calibrated_scores_train_vs_oot | 0.8655 | red      |
| feature            |     csi | status   | comparison   |
|:-------------------|--------:|:---------|:-------------|
| unemployment_rate  | 12.4232 | red      | train_vs_oot |
| interest_rate      | 12.3887 | red      | train_vs_oot |
| loan_interest_rate |  0.666  | red      | train_vs_oot |
| credit_score       |  0.0728 | green    | train_vs_oot |
| revolving_util     |  0.0648 | green    | train_vs_oot |
| num_delinq_2yrs    |  0.0638 | green    | train_vs_oot |
| has_delinq         |  0.0638 | green    | train_vs_oot |
| annual_income      |  0.0292 | green    | train_vs_oot |
| debt_to_income     |  0.016  | green    | train_vs_oot |
| loan_amount        |  0.0014 | green    | train_vs_oot |
| employment_length  |  0.0006 | green    | train_vs_oot |
| age                |  0.0006 | green    | train_vs_oot |
| num_open_accounts  |  0.0002 | green    | train_vs_oot |
| home_ownership     |  0.0002 | green    | train_vs_oot |
| loan_term          |  0.0001 | green    | train_vs_oot |
| purpose            |  0.0001 | green    | train_vs_oot |
Red flags: unemployment_rate, interest_rate, loan_interest_rate.

## 5. Stress sensitivity
| model               | scenario          |   mean_pd |   p90_pd |   delta_vs_baseline_pp |
|:--------------------|:------------------|----------:|---------:|-----------------------:|
| lightgbm            | baseline          |    0.1111 |   0.233  |                 0      |
| logistic_regression | baseline          |    0.1386 |   0.2262 |                 0      |
| xgboost             | baseline          |    0.1108 |   0.1923 |                 0      |
| lightgbm            | unemployment_+2pp |    0.1111 |   0.233  |                 0      |
| logistic_regression | unemployment_+2pp |    0.2262 |   0.3561 |                 8.7605 |
| xgboost             | unemployment_+2pp |    0.1108 |   0.1923 |                 0      |
| lightgbm            | unemployment_+4pp |    0.1111 |   0.233  |                 0      |
| logistic_regression | unemployment_+4pp |    0.3312 |   0.4706 |                19.257  |
| xgboost             | unemployment_+4pp |    0.1108 |   0.1923 |                 0      |
| lightgbm            | interest_+150bps  |    0.1111 |   0.233  |                 0      |
| logistic_regression | interest_+150bps  |    0.1728 |   0.3415 |                 3.4145 |
| xgboost             | interest_+150bps  |    0.1108 |   0.1923 |                 0      |

## 6. Explainability
- Global SHAP summary + bar in reports/figures/; local waterfalls for top high-risk OOT loans.

## 7. Limitations & intended use
- Synthetic data for methodology demo; recalibrate on real portfolio before any production use.
- PDs reflect the 2022-2026 regime; material macro breaks require revalidation.
- Not a credit decision system; MRM review required before deployment.

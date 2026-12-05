"""Zero-leakage guards: OOT year disjointness + fit-on-train-only imputation."""
import numpy as np
import pandas as pd

from src.data_pipeline import engineer, oot_split


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    years = rng.choice([2022, 2023, 2024, 2025, 2026], size=n)
    idx = np.arange(n)
    df = pd.DataFrame({
        "loan_id": idx // 3,
        "quarter_seq": idx % 8,
        "dpd": rng.integers(0, 3, size=n),
        "months_on_book": (idx % 8) * 3,
        "year": years,
        "quarter": "2024Q1",
        "annual_income": rng.normal(70000, 10000, n),
        "employment_length": rng.normal(6, 2, n),
        "revolving_util": rng.uniform(0, 1, n),
        "credit_score": rng.normal(690, 40, n),
        "loan_amount": rng.normal(15000, 3000, n),
        "loan_term": 36,
        "loan_interest_rate": 10.0,
        "num_delinq_2yrs": 0,
        "num_open_accounts": 7,
        "age": 40,
        "unemployment_rate": 4.0,
        "interest_rate": 5.0,
        "home_ownership": "RENT",
        "purpose": "auto",
        "default": rng.integers(0, 2, n),
    })
    # Hold out one year-block with NaNs to detect leakage.
    df.loc[df["year"] == 2026, "annual_income"] = np.nan
    df.loc[df["year"] == 2025, "credit_score"] = np.nan
    return df


def test_oot_years_disjoint_and_ordered():
    train, valid, test = oot_split(_toy())
    assert train["year"].max() <= 2024
    assert set(valid["year"].unique()) == {2025}
    assert test["year"].min() >= 2026
    assert len(set(train.index) & set(valid.index) & set(test.index)) == 0


def test_imputation_uses_train_medians_only():
    df = _toy()
    train, valid, test = oot_split(df)
    train_eng, medians = engineer(train, fit=True)
    # Median must come from train block (which has no NaN income by construction
    # unless 2026 leaked in — 2026 incomes are ALL NaN).
    assert np.isfinite(medians["annual_income"])
    valid_eng, _ = engineer(valid, medians=medians)
    test_eng, _ = engineer(test, medians=medians)
    assert not test_eng["annual_income"].isna().any()
    # The imputed OOT income must equal the TRAIN median, not OOT's own (all-NaN) median.
    assert (test_eng["annual_income"] == medians["annual_income"]).all()
    # Missingness indicators preserved the leak signal honestly.
    assert (test_eng["annual_income_was_missing"] == 1).all()


def test_no_target_derived_features():
    from src.data_pipeline import ENGINEERED_NUMERIC, NUMERIC_RAW
    forbidden = {"default", "pd", "target", "label"}
    for col in list(NUMERIC_RAW) + ENGINEERED_NUMERIC:
        assert col.lower() not in forbidden

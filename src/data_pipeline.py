"""Leakage-safe data pipeline: SQL load -> OOT split -> rolling windows -> fit-on-train features.

OOT policy (strict, no shuffling across time):
    train      : observation year <= 2024
    validation : observation year == 2025
    test (OOT) : observation year >= 2026

Two leakage controls:
  1. All imputation statistics / encoders are fit on TRAIN ONLY.
  2. Rolling delinquency features are computed with CAUSAL SQL window frames
     (PARTITION BY loan_id ORDER BY quarter_seq ROWS BETWEEN n PRECEDING AND
     CURRENT ROW) — each observation sees only its own loan's past, never the
     future. Computing them on the full panel before splitting is therefore
     safe (no cross-row and no cross-time leakage).

Note on labels: `default` = charge-off within the next 4 quarters, so train
labels mature into 2025. That is standard OOT practice (labels are known by
training time; no validation-period *features* are used) — not leakage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "default"
TRAIN_MAX_YEAR = 2024
VALID_YEARS = (2025,)
TEST_MIN_YEAR = 2026

# Known at observation time (no future info). quarter_seq/year/loan_id excluded
# from features (time index / split key / identifier).
NUMERIC_RAW = [
    "age", "annual_income", "employment_length", "credit_score",
    "loan_amount", "loan_term", "loan_interest_rate", "revolving_util",
    "dpd", "num_open_accounts", "months_on_book",
    "unemployment_rate", "interest_rate",
]
CATEGORICAL = ["home_ownership", "purpose"]
ENGINEERED_NUMERIC = [
    "debt_to_income", "utilization_clipped", "utilization_high",
    "dpd30_count_4q", "dpd_max_4q", "num_delinq_2yrs", "ever_60_12m",
    "has_delinq", "severe_delinq",
    "annual_income_was_missing", "employment_length_was_missing",
    "revolving_util_was_missing", "credit_score_was_missing",
]

ROLLING_SQL = """
SELECT *,
    SUM(CASE WHEN dpd >= 1 THEN 1 ELSE 0 END)
        OVER w4 AS dpd30_count_4q,
    MAX(dpd) OVER w4 AS dpd_max_4q,
    SUM(CASE WHEN dpd >= 1 THEN 1 ELSE 0 END)
        OVER w8 AS num_delinq_2yrs,
    MAX(CASE WHEN dpd >= 2 THEN 1 ELSE 0 END)
        OVER w4 AS ever_60_12m
FROM df
WINDOW
    w4 AS (PARTITION BY loan_id ORDER BY quarter_seq
           ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
    w8 AS (PARTITION BY loan_id ORDER BY quarter_seq
           ROWS BETWEEN 7 PRECEDING AND CURRENT ROW)
"""


@dataclass
class PipelineArtifacts:
    feature_names: list[str] = field(default_factory=list)
    numeric_medians: dict = field(default_factory=dict)
    preprocessor: object | None = None


def load_loans(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load via SQL (prefers DuckDB, falls back to Parquet)."""
    data_dir = Path(data_dir)
    db = data_dir / "loans.duckdb"
    pq = data_dir / "loan_data.parquet"
    if db.exists():
        con = duckdb.connect(str(db), read_only=True)
        df = con.execute("SELECT * FROM loans").df()
        con.close()
        return df
    if pq.exists():
        return pd.read_parquet(pq)
    raise FileNotFoundError(f"No dataset found in {data_dir} — run scripts/generate_loan_data.py first.")


def oot_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["year"] <= TRAIN_MAX_YEAR].copy()
    valid = df[df["year"].isin(list(VALID_YEARS))].copy()
    test = df[df["year"] >= TEST_MIN_YEAR].copy()
    assert len(train) and len(valid) and len(test), "OOT split produced an empty partition."
    # Hard guard: no time-travel between partitions.
    assert train["year"].max() < valid["year"].min() <= valid["year"].max() < test["year"].min()
    return train, valid, test


def _add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["annual_income", "employment_length", "revolving_util", "credit_score"]:
        df[f"{col}_was_missing"] = df[col].isna().astype(int)
    return df


def apply_rolling_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Causal trailing delinquency features via SQL window functions.

    Falls back to the legacy static-count path when panel columns are absent
    (unit-test toy frames).
    """
    if not {"loan_id", "quarter_seq", "dpd"} <= set(df.columns):
        out = df.copy()
        if "num_delinq_2yrs" in out.columns:
            out["dpd30_count_4q"] = out["num_delinq_2yrs"].clip(upper=4)
            out["dpd_max_4q"] = (out["num_delinq_2yrs"] > 0).astype(int) * 2
            out["ever_60_12m"] = (out["num_delinq_2yrs"] >= 2).astype(int)
        else:
            out["dpd30_count_4q"] = 0
            out["dpd_max_4q"] = 0
            out["num_delinq_2yrs"] = 0
            out["ever_60_12m"] = 0
        return out
    con = duckdb.connect()
    con.register("df", df)
    out = con.execute(ROLLING_SQL).df()
    con.close()
    return out


def engineer(df: pd.DataFrame, medians: dict | None = None, fit: bool = False) -> tuple[pd.DataFrame, dict]:
    """Engineer features. When fit=True, compute train medians; else apply given medians."""
    df = _add_missing_indicators(df)
    df = apply_rolling_windows(df)
    if fit:
        medians = {c: float(df[c].median()) for c in
                   ["annual_income", "employment_length", "revolving_util", "credit_score"]}
    assert medians is not None
    for col, med in medians.items():
        df[col] = df[col].fillna(med)

    income = df["annual_income"].clip(lower=1.0)
    df["debt_to_income"] = df["loan_amount"] / income
    df["utilization_clipped"] = df["revolving_util"].clip(0.0, 1.0)
    df["utilization_high"] = (df["revolving_util"] > 0.8).astype(int)
    df["has_delinq"] = (df["dpd30_count_4q"] > 0).astype(int)
    df["severe_delinq"] = (df["dpd_max_4q"] >= 2).astype(int)
    return df, medians


def build_preprocessor() -> ColumnTransformer:
    numeric = NUMERIC_RAW + ENGINEERED_NUMERIC
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # safety net; medians already applied
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, CATEGORICAL),
    ])


def prepare(data_dir: str | Path = "data", models_dir: str | Path = "models"):
    """Full pipeline. Returns (X_train, X_valid, X_test, y_*, preprocessor, feature_names, raw_parts)."""
    df = load_loans(data_dir)
    train_df, valid_df, test_df = oot_split(df)

    train_df, medians = engineer(train_df, fit=True)
    valid_df, _ = engineer(valid_df, medians=medians)
    test_df, _ = engineer(test_df, medians=medians)

    pre = build_preprocessor()
    X_train = pre.fit_transform(train_df)
    X_valid = pre.transform(valid_df)
    X_test = pre.transform(test_df)
    feature_names = list(pre.get_feature_names_out())

    y_train = train_df[TARGET].to_numpy()
    y_valid = valid_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"preprocessor": pre, "medians": medians, "feature_names": feature_names},
                models_dir / "preprocessor.pkl")

    raw = {"train": train_df, "valid": valid_df, "test": test_df}
    return X_train, X_valid, X_test, y_train, y_valid, y_test, pre, feature_names, raw

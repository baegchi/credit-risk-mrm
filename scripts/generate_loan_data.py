"""Generate a realistic 100k-row multi-quarter loan performance dataset.

Quarters: 2022-Q1 .. 2026-Q2 (18 quarters). Stored as Parquet + DuckDB.
- Target default rate ~6-8% overall.
- Missing values in selected columns.
- Macro indicators per quarter (unemployment_rate, interest_rate).
- Intentional distribution drift in 2025-2026 (lower income/credit score,
  higher utilization + higher unemployment/interest rates).

Usage:
    python scripts/generate_loan_data.py --n 100000 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

QUARTERS = [
    f"{y}Q{q}"
    for y in (2022, 2023, 2024, 2025)
    for q in (1, 2, 3, 4)
] + ["2026Q1", "2026Q2"]

# Quarterly macro series (unemployment %, fed-funds-like rate %).
MACRO = {
    "2022Q1": (3.8, 0.50), "2022Q2": (3.6, 1.00), "2022Q3": (3.5, 2.50), "2022Q4": (3.6, 4.00),
    "2023Q1": (3.5, 4.50), "2023Q2": (3.6, 5.00), "2023Q3": (3.8, 5.25), "2023Q4": (3.7, 5.25),
    "2024Q1": (3.8, 5.25), "2024Q2": (4.0, 5.25), "2024Q3": (4.1, 5.00), "2024Q4": (4.0, 4.75),
    "2025Q1": (4.6, 5.25), "2025Q2": (4.9, 5.50), "2025Q3": (5.1, 5.50), "2025Q4": (5.3, 5.75),
    "2026Q1": (5.5, 5.75), "2026Q2": (5.6, 6.00),
}

HOME_OWNERSHIP = ["RENT", "MORTGAGE", "OWN"]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "auto", "small_business", "other"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 100_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Roughly equal rows per quarter with jitter.
    base = n // len(QUARTERS)
    counts = [base] * len(QUARTERS)
    counts[-1] += n - sum(counts)

    frames = []
    loan_seq = 0
    for qi, q in enumerate(QUARTERS):
        m = counts[qi]
        drift = q >= "2025Q1"  # intentional drift window (string compare works for this range)
        year = int(q[:4])

        unemp, fed = MACRO[q]
        unemp_j = unemp + rng.normal(0, 0.08, m)
        fed_j = fed + rng.normal(0, 0.05, m)

        age = np.clip(rng.normal(41, 11, m), 19, 75).astype(int)
        # Drift: incomes ~8% lower, credit scores ~15 pts lower post-2025.
        income_mu = np.log(72_000) - (0.085 if drift else 0.0)
        annual_income = np.clip(rng.lognormal(income_mu, 0.55, m), 15_000, 400_000)
        emp_length = np.clip(rng.normal(6.5, 4.0, m), 0, 30)
        cs_mu = 688 - (16 if drift else 0)
        credit_score = np.clip(rng.normal(cs_mu, 58, m), 420, 850)
        loan_amount = np.clip(rng.lognormal(np.log(16_500), 0.65, m), 1_000, 80_000)
        loan_term = rng.choice([36, 60], size=m, p=[0.62, 0.38])
        # Loan-level rate tracks fed funds + risk premium.
        loan_rate = np.clip(fed_j + rng.normal(7.5, 2.2, m) + (850 - credit_score) / 220.0, 4.0, 29.0)
        # Drift: utilization higher in 2025+.
        util_a = 2.6 if not drift else 3.1
        revolving_util = np.clip(rng.beta(util_a, 5.2, m) * 1.25, 0.0, 1.25)
        num_delinq = rng.poisson(0.35 + (0.18 if drift else 0.0), m)
        num_delinq = np.clip(num_delinq, 0, 8)
        num_open_accts = np.clip(rng.poisson(7.5, m), 1, 30)
        home = rng.choice(HOME_OWNERSHIP, size=m, p=[0.42, 0.40, 0.18])
        purpose = rng.choice(PURPOSES, size=m, p=[0.34, 0.24, 0.12, 0.10, 0.08, 0.12])

        dti_raw = (loan_amount / np.maximum(annual_income, 1.0)) * 100.0

        # True log-odds of default (calibrated for ~7% base rate).
        logit = (
            -4.58
            + 0.10 * (680 - credit_score) / 20.0
            + 1.00 * np.clip(revolving_util, 0, 1.2)
            + 0.65 * np.clip(dti_raw / 20.0, 0, 2.5)
            + 0.55 * np.clip(num_delinq, 0, 4)
            + 0.30 * (unemp_j - 3.8)
            + 0.18 * (fed_j - 4.0)
            - 0.012 * (annual_income / 50_000)
            - 0.010 * emp_length
            + 0.12 * (loan_term == 60).astype(float)
            + rng.normal(0, 0.30, m)
        )
        pd_true = _sigmoid(logit)
        default = (rng.uniform(size=m) < pd_true).astype(int)

        df = pd.DataFrame({
            "loan_id": np.arange(loan_seq, loan_seq + m),
            "quarter": q,
            "year": year,
            "quarter_num": int(q[-1]),
            "age": age,
            "annual_income": annual_income,
            "employment_length": emp_length,
            "credit_score": credit_score,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "loan_interest_rate": loan_rate,
            "home_ownership": home,
            "purpose": purpose,
            "revolving_util": revolving_util,
            "num_delinq_2yrs": num_delinq,
            "num_open_accounts": num_open_accts,
            "unemployment_rate": np.round(unemp_j, 3),
            "interest_rate": np.round(fed_j, 3),
            "default": default,
        })
        loan_seq += m
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # Inject missing values (MCAR-ish).
    for col, frac in [
        ("annual_income", 0.05),
        ("employment_length", 0.04),
        ("revolving_util", 0.03),
        ("credit_score", 0.01),
    ]:
        mask = rng.uniform(size=len(data)) < frac
        data.loc[mask, col] = np.nan

    # Shuffle so file order carries no time signal beyond `quarter`.
    data = data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="data")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = generate(n=args.n, seed=args.seed)
    rate = df["default"].mean()
    print(f"rows={len(df):,} default_rate={rate:.4f} "
          f"quarters={df['quarter'].nunique()} range={df['quarter'].min()}..{df['quarter'].max()}")

    pq = outdir / "loan_data.parquet"
    db = outdir / "loans.duckdb"
    df.to_parquet(pq, index=False)
    con = duckdb.connect(str(db))
    con.execute("DROP TABLE IF EXISTS loans")
    con.execute("CREATE TABLE loans AS SELECT * FROM df")
    print(f"wrote {pq} and {db} (table loans)")
    # Per-quarter default rates for the log.
    print(df.groupby("quarter")["default"].agg(["mean", "size"]).round(4).to_string())


if __name__ == "__main__":
    main()

"""Generate a realistic 100k-row multi-quarter LOAN PANEL dataset.

Design (performing-book panel, one row = loan x observation quarter):
- ~14k loans originated 2020Q1-2026Q1, observed 2022Q1-2026Q2 while alive.
- Each loan carries a quarterly DPD state chain {0=current, 1=30DPD, 2=60DPD}
  driven by borrower risk + quarterly macro. 90+ DPD = charge-off (absorbing,
  loan exits the panel — the performing book never shows dpd=3).
- Target `default` = charge-off within the NEXT 4 quarters (forward 12M),
  computed from lifetimes simulated through 2027Q2 (label-only future macro).
- Macro per quarter (unemployment_rate, interest_rate); 2025-2026 stress regime.
- Borrower drift: 2025+ vintages have lower income/scores, higher utilization.
- Missing values: per-loan income/emp_length/credit gaps + per-row util gaps.

Stored as Parquet + DuckDB. Row count is exact (whole shuffled loans, head N).

Usage:
    python scripts/generate_loan_data.py --n 100000 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# Observation window 2022Q1..2026Q2 -> seq 0..17. Lifetimes simulated to 2027Q2 (seq 21).
SEQ0_YEAR, SEQ0_Q = 2022, 1
N_OBS_Q = 18
SIM_END_SEQ = 21


def seq_to_yq(seq: int) -> tuple[int, int]:
    q = (SEQ0_Q - 1 + seq) % 4 + 1
    y = SEQ0_YEAR + (SEQ0_Q - 1 + seq) // 4
    return y, q


QUARTERS = [f"{y}Q{q}" for seq in range(N_OBS_Q) for (y, q) in [seq_to_yq(seq)]]

# Quarterly macro: observed (seq 0..17) + label-only future (18..21).
MACRO = {
    0: (3.8, 0.50), 1: (3.6, 1.00), 2: (3.5, 2.50), 3: (3.6, 4.00),
    4: (3.5, 4.50), 5: (3.6, 5.00), 6: (3.8, 5.25), 7: (3.7, 5.25),
    8: (3.8, 5.25), 9: (4.0, 5.25), 10: (4.1, 5.00), 11: (4.0, 4.75),
    12: (4.6, 5.25), 13: (4.9, 5.50), 14: (5.1, 5.50), 15: (5.3, 5.75),
    16: (5.5, 5.75), 17: (5.6, 6.00),
    18: (5.4, 5.75), 19: (5.2, 5.50), 20: (5.0, 5.50), 21: (4.8, 5.25),
}

HOME_OWNERSHIP = ["RENT", "MORTGAGE", "OWN"]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "auto", "small_business", "other"]

# Quarterly transition calibration (tuned so forward-12M default ~= 7%).
C0 = -4.55


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _simulate_loans(n_loans: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    orig_seq = rng.integers(-8, 17, size=n_loans)  # 2020Q1 .. 2026Q1
    drift_vintage = orig_seq >= 12  # originated 2025+

    age0 = np.clip(rng.normal(41, 11, n_loans), 19, 75).astype(int)
    income_mu = np.log(72_000) - 0.085 * drift_vintage
    annual_income = np.clip(rng.lognormal(income_mu, 0.55), 15_000, 400_000)
    emp_length = np.clip(rng.normal(6.5, 4.0, n_loans), 0, 30)
    cs_mu = 688 - 16 * drift_vintage
    credit_score = np.clip(rng.normal(cs_mu, 58, n_loans), 420, 850)
    loan_amount = np.clip(rng.lognormal(np.log(16_500), 0.65, n_loans), 1_000, 80_000)
    loan_term = rng.choice([36, 60], size=n_loans, p=[0.62, 0.38])
    term_q = (loan_term // 12 * 4).astype(int)
    home = rng.choice(HOME_OWNERSHIP, size=n_loans, p=[0.42, 0.40, 0.18])
    purpose = rng.choice(PURPOSES, size=n_loans, p=[0.34, 0.24, 0.12, 0.10, 0.08, 0.12])
    util_base = np.clip(
        rng.beta(np.where(drift_vintage, 3.1, 2.6), 5.2, n_loans) * 1.25, 0.0, 1.25)
    loan_re = rng.normal(0, 0.6, n_loans)  # unobserved borrower frailty

    fed_at_orig = np.array([MACRO[max(s, 0)][1] for s in orig_seq])
    loan_rate = np.clip(
        fed_at_orig + rng.normal(7.5, 2.2, n_loans) + (850 - credit_score) / 220.0, 4.0, 29.0)
    num_open = np.clip(rng.poisson(7.5, n_loans), 1, 30)
    dti_pct = loan_amount / np.maximum(annual_income, 1.0) * 100.0

    miss_income = rng.uniform(size=n_loans) < 0.05
    miss_emp = rng.uniform(size=n_loans) < 0.04
    miss_cs = rng.uniform(size=n_loans) < 0.01

    for i in range(n_loans):
        o = int(orig_seq[i])
        end_sim = min(o + int(term_q[i]), SIM_END_SEQ + 1)  # exclusive
        if end_sim <= 0:
            continue
        risk = (
            C0
            + 0.10 * (680 - credit_score[i]) / 20.0
            + 1.00 * util_base[i]
            + 0.65 * min(dti_pct[i] / 20.0, 2.5)
            + loan_re[i]
        )
        # Simulate DPD chain over the whole lifetime (needed for forward labels).
        seqs, dpds, utils, unemps, feds = [], [], [], [], []
        dpd = 0
        util = util_base[i]
        charge_seq: int | None = None
        r_loan = np.random.default_rng(seed * 1_000_003 + i)
        for s in range(max(o, -8), end_sim):
            u, f = MACRO[max(s, 0)]
            uj = u + r_loan.normal(0, 0.08)
            fj = f + r_loan.normal(0, 0.05)
            macro = 0.30 * (uj - 3.8) + 0.18 * (fj - 4.0)
            r = risk + macro
            if dpd == 0:
                dpd = 1 if r_loan.uniform() < _sigmoid(r - 0.28).item() else 0
            elif dpd == 1:
                u_ = r_loan.uniform()
                p_worse, p_cure = _sigmoid(r + 2.70).item(), 0.45
                dpd = 2 if u_ < p_worse else (0 if u_ < p_worse + p_cure else 1)
            elif dpd == 2:
                u_ = r_loan.uniform()
                p_co, p_cure = _sigmoid(r + 3.35).item(), 0.35
                if u_ < p_co:
                    charge_seq = s
                    break
                dpd = 1 if u_ < p_co + p_cure else 2
            util = float(np.clip(0.7 * util + 0.3 * util_base[i] + r_loan.normal(0, 0.05), 0.0, 1.25))
            seqs.append(s)
            dpds.append(dpd)
            utils.append(util)
            unemps.append(uj)
            feds.append(fj)
        if not seqs:
            continue
        seqs_arr = np.array(seqs)
        # Observation rows: performing book within 2022Q1..2026Q2, dpd<3 by construction.
        for k, s in enumerate(seqs):
            if s < 0 or s > 17:
                continue
            y, q = seq_to_yq(s)
            default = int(charge_seq is not None and s < charge_seq <= s + 4)
            rows.append({
                "loan_id": i, "quarter_seq": s, "quarter": f"{y}Q{q}", "year": y,
                "age": int(age0[i] + max(s - o, 0) // 4),
                "annual_income": np.nan if miss_income[i] else annual_income[i],
                "employment_length": np.nan if miss_emp[i] else emp_length[i],
                "credit_score": np.nan if miss_cs[i] else credit_score[i],
                "loan_amount": loan_amount[i], "loan_term": int(loan_term[i]),
                "loan_interest_rate": loan_rate[i],
                "home_ownership": home[i], "purpose": purpose[i],
                "revolving_util": utils[k],
                "num_open_accounts": int(num_open[i]),
                "dpd": int(dpds[k]),
                "months_on_book": int(max(s - o, 0) * 3),
                "unemployment_rate": round(float(unemps[k]), 3),
                "interest_rate": round(float(feds[k]), 3),
                "default": default,
            })
    df = pd.DataFrame(rows)
    # Per-row util gaps.
    mask = rng.uniform(size=len(df)) < 0.03
    df.loc[mask, "revolving_util"] = np.nan
    return df


def generate(n: int = 100_000, seed: int = 42) -> pd.DataFrame:
    # Oversample loans, shuffle vintages, then take whole loans up to exactly n rows.
    df = _simulate_loans(n_loans=16_000, seed=seed)
    order = np.random.default_rng(seed + 1).permutation(df["loan_id"].unique())
    rank = {lid: r for r, lid in enumerate(order)}
    df["__r"] = df["loan_id"].map(rank)
    df = df.sort_values(["__r", "quarter_seq"]).drop(columns="__r")
    if len(df) < n:
        raise RuntimeError(f"panel too small ({len(df)} rows); increase n_loans")
    return df.head(n).reset_index(drop=True)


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
    print(f"rows={len(df):,} loans={df['loan_id'].nunique():,} default_rate={rate:.4f} "
          f"quarters={df['quarter'].nunique()} range={df['quarter'].min()}..{df['quarter'].max()}")
    print(f"avg_obs_per_loan={len(df) / df['loan_id'].nunique():.2f}")

    pq = outdir / "loan_data.parquet"
    db = outdir / "loans.duckdb"
    df.to_parquet(pq, index=False)
    con = duckdb.connect(str(db))
    con.execute("DROP TABLE IF EXISTS loans")
    con.execute("CREATE TABLE loans AS SELECT * FROM df")
    print(f"wrote {pq} and {db} (table loans)")
    print(df.groupby("quarter")["default"].agg(["mean", "size"]).round(4).to_string())


if __name__ == "__main__":
    main()

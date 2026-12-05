"""Model output bounds + calibration-table sanity."""
import numpy as np
import pandas as pd

from src.utils import calibration_by_decile, discrimination_metrics


def _toy_scores(seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=2000) < 0.07).astype(int)
    p = np.clip(rng.beta(2, 12, 2000) + 0.3 * y, 0, 1)
    return y, p


def test_probs_in_unit_interval_and_metrics_sane():
    y, p = _toy_scores()
    assert p.min() >= 0.0 and p.max() <= 1.0
    m = discrimination_metrics(y, p)
    assert 0.5 < m["roc_auc"] <= 1.0
    assert -1.0 <= m["gini"] <= 1.0
    assert 0.0 <= m["brier"] <= 1.0
    assert m["n"] == len(y)


def test_calibration_table_monotoneish_and_hl_finite():
    y, p = _toy_scores()
    t = calibration_by_decile(y, p)
    assert len(t) == 10
    assert set(["decile", "n", "mean_pred", "obs_rate", "hl_stat"]) <= set(t.columns)
    assert np.isfinite(t["hl_stat"]).all()
    # Higher predicted deciles should broadly observe higher default rates.
    assert t["obs_rate"].iloc[-1] >= t["obs_rate"].iloc[0]


def test_saved_models_predict_bounded_probabilities():
    """Integration: if artifacts exist, every model outputs valid probabilities."""
    from pathlib import Path
    import joblib
    models_dir = Path(__file__).resolve().parents[1] / "models"
    files = [p for p in models_dir.glob("*.pkl") if p.stem != "preprocessor"]
    if not files:
        import pytest
        pytest.skip("models not trained yet — run main.py first.")
    bundle = joblib.load(models_dir / "preprocessor.pkl")
    rng = np.random.default_rng(7)
    import pandas as pd
    sample = pd.DataFrame({
        "age": [40], "annual_income": [70000.0], "employment_length": [5.0],
        "credit_score": [700.0], "loan_amount": [15000.0], "loan_term": [36],
        "loan_interest_rate": [10.0], "revolving_util": [0.4],
        "dpd": [1], "num_open_accounts": [7], "months_on_book": [15],
        "unemployment_rate": [4.0], "interest_rate": [5.0],
        "home_ownership": ["RENT"], "purpose": ["auto"],
        "debt_to_income": [15000 / 70000], "utilization_clipped": [0.4],
        "utilization_high": [0], "dpd30_count_4q": [1], "dpd_max_4q": [1],
        "num_delinq_2yrs": [1], "ever_60_12m": [0],
        "has_delinq": [1], "severe_delinq": [0],
        "annual_income_was_missing": [0], "employment_length_was_missing": [0],
        "revolving_util_was_missing": [0], "credit_score_was_missing": [0],
    })
    X = bundle["preprocessor"].transform(sample)
    for p in files:
        mdl = joblib.load(p)
        probs = mdl.predict_proba(X)[:, 1]
        assert probs.shape == (1,)
        assert 0.0 <= probs[0] <= 1.0, f"{p.stem} out of bounds: {probs[0]}"

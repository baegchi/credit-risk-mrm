"""PSI math: known values, symmetry handling, thresholds, identical-distribution ~0."""
import numpy as np
import pandas as pd

from src.utils import population_stability_index, psi_status


def test_identical_distributions_psi_near_zero():
    rng = np.random.default_rng(0)
    e = pd.Series(rng.normal(0, 1, 5000))
    a = pd.Series(rng.normal(0, 1, 5000))
    val, detail = population_stability_index(e, a)
    assert val < 0.05
    assert set(detail.columns) == {"bin", "expected_pct", "actual_pct", "contribution"}


def test_known_shift_gives_red_psi():
    e = pd.Series(np.zeros(1000))
    a = pd.Series(np.ones(1000))
    val, _ = population_stability_index(e, a)
    assert val > 0.25
    assert psi_status(val) == "red"


def test_thresholds():
    assert psi_status(0.05) == "green"
    assert psi_status(0.10) == "amber"
    assert psi_status(0.20) == "amber"
    assert psi_status(0.25) == "amber"
    assert psi_status(0.26) == "red"


def test_categorical_psi():
    e = pd.Series(["a"] * 800 + ["b"] * 200)
    a = pd.Series(["a"] * 800 + ["b"] * 200)
    val, _ = population_stability_index(e, a)
    assert abs(val) < 1e-9
    b = pd.Series(["a"] * 100 + ["b"] * 900)
    val2, _ = population_stability_index(e, b)
    assert val2 > 0.25

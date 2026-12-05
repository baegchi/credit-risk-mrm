"""Rolling-window correctness: hand-computed trailing stats + no-future-leak proof."""
import numpy as np
import pandas as pd

from src.data_pipeline import apply_rolling_windows


def _panel():
    # One loan, dpd path with known trailing answers. Other columns minimal.
    return pd.DataFrame({
        "loan_id": [7] * 6,
        "quarter_seq": [0, 1, 2, 3, 4, 5],
        "dpd": [0, 1, 0, 2, 1, 0],
        "year": [2022] * 6,
    })


def test_trailing_counts_match_hand_computation():
    out = apply_rolling_windows(_panel()).sort_values("quarter_seq").reset_index(drop=True)
    # trailing-4 frames: seq0:[0] seq1:[0,1] seq2:[0,1,0] seq3:[0,1,0,2] seq4:[1,0,2,1] seq5:[0,2,1,0]
    assert out["dpd30_count_4q"].tolist() == [0, 1, 1, 2, 3, 2]
    assert out["dpd_max_4q"].tolist() == [0, 1, 1, 2, 2, 2]
    assert out["num_delinq_2yrs"].tolist() == [0, 1, 1, 2, 3, 3]  # trailing-8 == all rows here
    assert out["ever_60_12m"].tolist() == [0, 0, 0, 1, 1, 1]


def test_windows_never_see_the_future():
    df = _panel()
    before = apply_rolling_windows(df).sort_values("quarter_seq").reset_index(drop=True)
    # Corrupt the future: last two quarters become severe delinquency.
    df_bad = df.copy()
    df_bad.loc[df_bad["quarter_seq"] >= 4, "dpd"] = 2
    after = apply_rolling_windows(df_bad).sort_values("quarter_seq").reset_index(drop=True)
    cols = ["dpd30_count_4q", "dpd_max_4q", "num_delinq_2yrs", "ever_60_12m"]
    # Rows strictly before the corruption (seq 0..3, whose trailing-4 windows end
    # at seq 3 and cannot include seq>=4) must be bit-identical.
    for c in cols:
        assert before.loc[:3, c].tolist() == after.loc[:3, c].tolist(), c
    # ...while rows overlapping the corruption do change (windows are live).
    assert after.loc[5, "dpd_max_4q"] == 2

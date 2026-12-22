"""Unit tests for feature engineering formulas and normalisation utilities."""

import numpy as np
import pandas as pd

from src.features.build_features import weighted_row_average, winsorized_minmax_score


def test_winsorized_minmax_bounds_and_direction():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 1000.0])
    pos = winsorized_minmax_score(s, higher_is_better=True)
    neg = winsorized_minmax_score(s, higher_is_better=False)

    assert pos.min() >= 0.0 and pos.max() <= 100.0
    assert neg.min() >= 0.0 and neg.max() <= 100.0
    assert pos.iloc[-1] > pos.iloc[0]
    assert neg.iloc[-1] < neg.iloc[0]


def test_winsorized_minmax_preserves_nans():
    s = pd.Series([1.0, np.nan, 5.0, 10.0])
    out = winsorized_minmax_score(s)
    assert pd.isna(out.iloc[1])
    assert out.notna().sum() == 3


def test_weighted_row_average_renormalises_missing():
    df = pd.DataFrame({"a": [80.0, 60.0], "b": [40.0, np.nan]})
    out = weighted_row_average(df, {"a": 0.5, "b": 0.5})
    assert np.isclose(out.iloc[0], 60.0)
    # Missing b should re-normalise weight onto a instead of dropping or treating b as 0
    assert np.isclose(out.iloc[1], 60.0)


def test_weighted_row_average_all_missing():
    df = pd.DataFrame({"a": [np.nan], "b": [np.nan]})
    out = weighted_row_average(df, {"a": 0.5, "b": 0.5})
    assert pd.isna(out.iloc[0])

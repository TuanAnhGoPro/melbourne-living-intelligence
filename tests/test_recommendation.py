"""Unit tests for the constraint-based suburb recommendation engine."""

import numpy as np
import pandas as pd
import pytest

from src.recommendation.engine import UserPreferences, recommend_suburbs, validate_and_resolve_weights


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "zone_id": "a",
                "suburb_zone": "Budget West",
                "region": "Outer Western Melbourne",
                "rent_2br_flat_weekly": 420.0,
                "rent_all_weekly": 450.0,
                "distance_cbd_km": 18.0,
                "distance_deakin_burwood_km": 30.0,
                "affordability_score": 90.0,
                "transport_score": 45.0,
                "lifestyle_score": 40.0,
                "employment_score": 55.0,
            },
            {
                "zone_id": "b",
                "suburb_zone": "Inner Transit",
                "region": "Inner Melbourne",
                "rent_2br_flat_weekly": 620.0,
                "rent_all_weekly": 640.0,
                "distance_cbd_km": 4.0,
                "distance_deakin_burwood_km": 12.0,
                "affordability_score": 35.0,
                "transport_score": 95.0,
                "lifestyle_score": 92.0,
                "employment_score": 80.0,
            },
            {
                "zone_id": "c",
                "suburb_zone": "Luxury Bay",
                "region": "Southern Melbourne",
                "rent_2br_flat_weekly": 950.0,
                "rent_all_weekly": 1100.0,
                "distance_cbd_km": 7.0,
                "distance_deakin_burwood_km": 14.0,
                "affordability_score": 15.0,
                "transport_score": 70.0,
                "lifestyle_score": 85.0,
                "employment_score": 88.0,
            },
            {
                "zone_id": "d",
                "suburb_zone": "Partial Data",
                "region": "North Eastern Melbourne",
                "rent_2br_flat_weekly": 500.0,
                "rent_all_weekly": 520.0,
                "distance_cbd_km": 12.0,
                "distance_deakin_burwood_km": 15.0,
                "affordability_score": 80.0,
                "transport_score": np.nan,
                "lifestyle_score": 60.0,
                "employment_score": 60.0,
            },
        ]
    )


def test_hard_budget_constraint_excludes_over_budget():
    df = _sample_df()
    prefs = UserPreferences(max_weekly_rent=650, max_distance_cbd_km=25, property_type="2 bedroom flat")
    recs, diag = recommend_suburbs(df, prefs)
    assert "Luxury Bay" not in recs["suburb_zone"].tolist()
    assert diag["zones_meeting_budget"] == 3


def test_profile_changes_ranking_order():
    df = _sample_df().iloc[:2].copy()
    aff_recs, _ = recommend_suburbs(
        df, UserPreferences(max_weekly_rent=700, max_distance_cbd_km=30, profile="Affordability-first")
    )
    trn_recs, _ = recommend_suburbs(
        df, UserPreferences(max_weekly_rent=700, max_distance_cbd_km=30, profile="Transit-first")
    )
    assert aff_recs.iloc[0]["suburb_zone"] == "Budget West"
    assert trn_recs.iloc[0]["suburb_zone"] == "Inner Transit"


def test_missing_pillar_reduces_confidence_label():
    df = _sample_df()
    recs, _ = recommend_suburbs(df, UserPreferences(max_weekly_rent=700, max_distance_cbd_km=30))
    partial = recs[recs["suburb_zone"] == "Partial Data"].iloc[0]
    assert partial["confidence"] == "Medium"
    assert "Transport access" in partial["missing_pillars"]


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        validate_and_resolve_weights(UserPreferences(max_weekly_rent=-100))
    with pytest.raises(ValueError):
        validate_and_resolve_weights(UserPreferences(custom_weights={"affordability": -1, "transport": 1}))
    with pytest.raises(ValueError):
        validate_and_resolve_weights(UserPreferences(property_type="Castle"))

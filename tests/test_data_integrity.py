"""Integration tests verifying processed datasets and schema integrity."""

import pandas as pd

from src.config import PROCESSED_DIR


def test_suburb_features_schema_and_uniqueness():
    df = pd.read_parquet(PROCESSED_DIR / "suburb_features.parquet")
    assert len(df) >= 100
    assert df["zone_id"].is_unique
    for col in ("affordability_score", "transport_score", "lifestyle_score", "employment_score", "overall_living_score"):
        valid = df[col].dropna()
        assert len(valid) >= 100
        assert valid.min() >= 0.0 and valid.max() <= 100.0


def test_rental_history_positive_and_valid_dates():
    df = pd.read_parquet(PROCESSED_DIR / "rental_history.parquet")
    assert len(df) > 10000
    rents = df["median_rent_weekly"].dropna()
    assert (rents > 0).all()
    assert df["period_date"].notna().all()


def test_transport_stops_within_melbourne_bounds():
    stops = pd.read_parquet(PROCESSED_DIR / "transport_stops.parquet")
    assert len(stops) > 10000
    assert set(stops["mode"].unique()).issubset({"train", "tram", "bus"})
    assert stops["lat"].between(-38.7, -37.3).all()
    assert stops["lon"].between(144.2, 146.0).all()

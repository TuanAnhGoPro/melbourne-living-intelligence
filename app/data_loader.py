"""Cached data and model artifact loaders for the Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR


@st.cache_data(ttl="1h")
def load_suburb_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "suburb_features.parquet")


@st.cache_data(ttl="1h")
def load_rental_history() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "rental_history.parquet")


@st.cache_data(ttl="1h")
def load_rental_latest() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "rental_latest.parquet")


@st.cache_data(ttl="1h")
def load_transport_stops() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "transport_stops.parquet")


@st.cache_data(ttl="1h")
def load_suburb_clusters() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "suburb_clusters.parquet")


@st.cache_data(ttl="1h")
def load_oof_predictions() -> pd.DataFrame:
    return pd.read_parquet(REPORTS_DIR / "rental_oof_predictions.parquet")


@st.cache_data(ttl="1h")
def load_json_report(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(ttl="1h")
def load_csv_report(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_resource
def load_rental_model_bundle() -> dict[str, Any]:
    return joblib.load(MODELS_DIR / "rental_price_pipeline.joblib")


def load_cleaning_report() -> dict[str, Any]:
    return load_json_report(str(PROCESSED_DIR / "cleaning_report.json"))


def load_sensitivity_report() -> dict[str, Any]:
    return load_json_report(str(PROCESSED_DIR / "sensitivity_summary.json"))


def load_rental_metrics() -> dict[str, Any]:
    return load_json_report(str(REPORTS_DIR / "rental_model_metrics.json"))


def load_clustering_metrics() -> dict[str, Any]:
    return load_json_report(str(REPORTS_DIR / "clustering_metrics.json"))


def load_cluster_profiles() -> pd.DataFrame:
    return load_csv_report(str(REPORTS_DIR / "cluster_profiles.csv"))


def load_permutation_importance() -> pd.DataFrame:
    return load_csv_report(str(REPORTS_DIR / "permutation_importance.csv"))


def load_shap_summary() -> pd.DataFrame | None:
    path = REPORTS_DIR / "shap_summary.csv"
    if not path.exists():
        return None
    return load_csv_report(str(path))


def load_error_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        load_csv_report(str(REPORTS_DIR / "error_by_property_type.csv")),
        load_csv_report(str(REPORTS_DIR / "error_by_region.csv")),
    )

"""Central configuration for paths, constants, and modelling defaults."""

from pathlib import Path

# Project root resolved relative to this file so scripts run from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
REPORTS_DIR = PROJECT_ROOT / "models" / "reports"

# Key reference coordinates in Greater Melbourne (WGS84 lat, lon)
MELBOURNE_CBD = (-37.8136, 144.9631)
DEAKIN_BURWOOD = (-37.8473, 145.1149)

# Maximum straight-line distance from CBD to keep the Greater Melbourne metro focus
MAX_CBD_DISTANCE_KM = 45.0

# Fixed seed for reproducible splits, clustering, and ensemble models
RANDOM_STATE = 42

# Sub-index default weights (baseline = equal weights for transparency)
DEFAULT_LIVING_WEIGHTS = {
    "affordability": 0.25,
    "transport": 0.25,
    "lifestyle": 0.25,
    "employment": 0.25,
}

# Predefined recommendation profiles exposed in the dashboard
PROFILE_WEIGHTS = {
    "Balanced": {
        "affordability": 0.30,
        "transport": 0.25,
        "lifestyle": 0.25,
        "employment": 0.20,
    },
    "Affordability-first": {
        "affordability": 0.55,
        "transport": 0.20,
        "lifestyle": 0.15,
        "employment": 0.10,
    },
    "Transit-first": {
        "affordability": 0.20,
        "transport": 0.50,
        "lifestyle": 0.15,
        "employment": 0.15,
    },
    "Amenities-first": {
        "affordability": 0.20,
        "transport": 0.20,
        "lifestyle": 0.45,
        "employment": 0.15,
    },
}


def ensure_directories() -> None:
    """Create expected project directories if they do not exist."""
    for path in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, MODELS_DIR, REPORTS_DIR, DOCS_DIR):
        path.mkdir(parents=True, exist_ok=True)

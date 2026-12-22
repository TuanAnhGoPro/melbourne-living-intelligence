# Melbourne Living Intelligence

An end-to-end **Data Science portfolio platform** integrating official Australian public datasets to explore housing affordability, public transport accessibility, urban amenities, local labour-market strength, and rental-market patterns across Greater Melbourne.

> **Central question:** *Which Melbourne suburb offers the best balance between affordability, accessibility, urban amenities, and local employment opportunities for a specific budget and lifestyle profile?*

---

## Key Features & Pipeline Modules

- **Reproducible ingestion (`src/data/download_data.py`):** Pulls 5 public datasets directly from official portals and writes SHA-256 checksums to `data/raw/source_manifest.json`.
- **Geographic & temporal harmonisation (`src/data/build_dataset.py`):** Maps **109 / 110** Greater Melbourne rental zones (including 48 composite hyphenated zones) to ABS 2021 SAL geographies using population-weighted aggregation and `cKDTree` spatial proximity metrics.
- **Composite indices & sensitivity checks (`src/features/build_features.py`):** Builds winsorised 0–100 indices for Affordability (proxy), Transport Accessibility (equal-weight Train/Tram/Bus baseline), Urban Amenities (proxy), and Local Labour Market (proxy), then quantifies rank shifts across alternative user profiles.
- **Supervised rental prediction (`src/models/train_rental_model.py`):** Evaluates baseline, linear, bagging, and boosting regressors under **5-fold `GroupKFold`** grouped by `zone_id` (preventing cross-property suburb leakage), with residual diagnostics, permutation importance, and SHAP global explanations.
- **Unsupervised suburb clustering (`src/models/train_clustering.py`):** K-Means sweep (`k = 2..8`) evaluated via silhouette, Davies-Bouldin, bootstrap ARI stability, Ward Agglomerative comparison, and 2D PCA visualisation. Labels are assigned strictly after inspecting cluster medians.
- **Explainable recommendation engine (`src/recommendation/engine.py`):** Separates hard constraints (max rent, CBD/Deakin Burwood distance) from soft preference weights, flags missing data via confidence badges, and reports local `±10%` weight-sensitivity stability.
- **Interactive dashboard (`app/streamlit_app.py`):** Multi-page Streamlit application (Overview, Explore suburbs map, Rental intelligence, Suburb clusters, Recommendations, Model insights).

---

## Datasets & Reference Periods

| Source | Publisher | Period | Coverage |
|---|---|---|---|
| Moving Annual Median Rents | Homes Victoria / DFFH (RTBA) | Mar 2000 – Jun 2026 | 78,661 rows, 110 metro zones |
| Census 2021 GCP (G01, G02, G43) | Australian Bureau of Statistics | 2021 Census | VIC Suburbs & Localities (SAL) |
| Public Transport Stops | PTV / Dept of Transport & Planning | Latest open snapshot | 24,600 cleaned metro stops |
| Victorian School Locations | Dept of Education Victoria | 2025 | 1,543 open metro schools |
| Postcode & Locality Centroids | `matthewproctor/australianpostcodes` | Community snapshot | `Lat_precise` / `Long_precise` |

*See [docs/data_dictionary.md](docs/data_dictionary.md) for variable definitions, units, and proxy labels.*

---

## Verified Experimental Results

### 1. Rental Level Prediction (5-fold `GroupKFold` on 628 rows, 109 unseen suburb zones)

| Model | MAE ($/wk) | Fold SD | RMSE ($/wk) | R² | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Dummy (Median Baseline) | $173.53 | ±$16.77 | $248.57 | -0.0712 | 24.13% |
| Ridge Regression | $78.69 | ±$6.84 | $111.35 | 0.7851 | 11.90% |
| Random Forest | $54.73 | ±$2.96 | $80.68 | 0.8872 | 7.82% |
| **HistGradientBoosting** | **$50.98** | **±$4.10** | **$75.76** | **0.9005** | **7.34%** |

- **Best segment:** `2 bedroom flat` (MAE `$30.79/wk`, median `$584/wk`).
- **Hardest segment:** `4 bedroom house` (MAE `$104.36/wk`, median `$880/wk`).
- **Spatial residual bias:** Underpredicts `Southern Melbourne` (`+$44.82/wk`) and `Mornington Peninsula` (`+$34.49/wk`); overpredicts `Outer Western Melbourne` (`-$43.73/wk`).

### 2. Suburb Clustering (`k = 4`, PCA 2D variance = `76.5%`)

- Internal validity: silhouette = `0.278`, Davies-Bouldin = `1.122`, bootstrap ARI = `0.803`, agreement vs Ward Agglomerative = `0.873` ARI.
- Archetypes: **Inner Transit & Young-Adult Hubs** (7 zones), **Inner-Middle Balanced Value** (34 zones), **Affluent Higher-Cost Suburbs** (29 zones), **Outer Bayside / Fringe Suburbs** (39 zones).

### 3. Weight Sensitivity vs Equal-Weight Baseline

- `Balanced`: `ρ = 0.997`, top-10 overlap `9/10`, mean rank shift `1.6`
- `Affordability-first`: `ρ = 0.933`, top-10 overlap `4/10`, mean rank shift `8.7`
- `Transit-first`: `ρ = 0.980`, top-10 overlap `7/10`, mean rank shift `5.0`
- `Amenities-first`: `ρ = 0.981`, top-10 overlap `8/10`, mean rank shift `4.7`

---

## Project Structure

```text
melbourne-living-intelligence/
├── .streamlit/config.toml
├── app/
│   ├── streamlit_app.py
│   ├── data_loader.py
│   └── app_pages/
│       ├── overview.py
│       ├── explore_suburbs.py
│       ├── rental_intelligence.py
│       ├── suburb_clustering.py
│       ├── recommendations.py
│       └── model_insights.py
├── data/
│   ├── raw/                  # Downloaded datasets + source_manifest.json
│   ├── external/             # Centroid & ABS SAL lookup references
│   └── processed/            # Cleaned Parquet tables, crosswalk, audit reports
├── docs/
│   ├── data_dictionary.md
│   ├── methodology.md
│   └── model_card.md
├── models/
│   ├── rental_price_pipeline.joblib
│   ├── clustering_pipeline.joblib
│   └── reports/              # CV metrics, OOF predictions, SHAP, cluster profiles
├── notebooks/
│   ├── 01_data_audit_and_eda.ipynb
│   └── 02_modelling_and_eval.ipynb
├── src/
│   ├── config.py
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── recommendation/
│   └── evaluation/
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.12+)
pip install -r requirements.txt

# 2. Download official open datasets (optional if already present)
python -m src.data.download_data

# 3. Run the end-to-end pipeline
python -m src.data.build_dataset
python -m src.features.build_features
python -m src.models.train_rental_model
python -m src.models.train_clustering

# 4. Run automated tests
pytest -v

# 5. Launch the interactive dashboard
streamlit run app/streamlit_app.py
```

---

## Limitations & Ethical Considerations

- **Median rent ≠ listing price:** Suburb medians summarise executed bonds and do not capture property condition, bedrooms quality, or street-level variance.
- **Temporal lag:** ABS Census demographics and incomes are from **2021**, whereas rental medians reflect leases ending **Jun 2026**.
- **Household income proxy:** High-income suburbs can appear "affordable" on a rent-to-income ratio even with high absolute dollar rents (e.g., `$650+/wk`).
- **Stop counts ≠ service quality:** Distance and stop density do not measure timetable frequency, transfers, or real door-to-door commute times.
- **Non-causal explanations:** Feature importance and SHAP indicate predictive associations, not causal effects.
- **Unmatched LGA zone:** `Yarra Ranges` is retained in raw history and explicitly excluded from SAL-joined modelling due to geography mismatch.

## Future Work

- Integrate GTFS timetable feeds for peak-hour travel time to Melbourne CBD and Deakin Burwood.
- Add OpenStreetMap POIs (supermarkets, parks, healthcare, cafés) to replace density/CBD proxies.
- Add time-series forecasting (`SARIMA` / lag-based models) using the 2000–2026 quarterly history with strict expanding-window temporal validation.
- Refresh demographic covariates when ABS 2026 Census data is released.

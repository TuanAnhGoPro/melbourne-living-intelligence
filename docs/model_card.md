# Model Card — Melbourne Rental Level Predictor

## Model Overview
- **Purpose:** Estimate suburb-level moving annual median weekly rent (`AUD/week`) for a given property type using observable spatial, demographic, transport, and amenity features.
- **Intended Use:** Exploratory rental-market benchmarking and decision-support comparisons. **Not** intended for automated tenant pricing, appraisal, or property-level investment advice.
- **Selected Model:** `HistGradientBoostingRegressor` (`max_iter=300`, `learning_rate=0.05`, `max_depth=5`, `min_samples_leaf=10`, `l2_regularization=1.0`, `random_state=42`).
- **Owner:** Personal Data Science Portfolio Project.

## Data & Validation
- **Training Data:** 628 suburb × property-type rows across 109 matched Greater Melbourne rental zones (`Jun 2026` Homes Victoria release merged with ABS 2021 Census SAL, PTV stops, and 2025 Victorian school locations).
- **Validation Scheme:** 5-fold `GroupKFold` grouped by `zone_id` (prevents cross-property suburb leakage).

## Out-of-Fold Benchmark Results

| Model | MAE ($/wk) | Fold SD | RMSE ($/wk) | R² | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Dummy (Median Baseline) | $173.53 | ±$16.77 | $248.57 | -0.0712 | 24.13% |
| Ridge Regression | $78.69 | ±$6.84 | $111.35 | 0.7851 | 11.90% |
| Random Forest | $54.73 | ±$2.96 | $80.68 | 0.8872 | 7.82% |
| **HistGradientBoosting** | **$50.98** | **±$4.10** | **$75.76** | **0.9005** | **7.34%** |

*(Exact live values are persisted in `models/reports/rental_model_metrics.json` and rendered on the Model Insights page.)*

## Error Analysis Highlights
- **Strongest segment:** `2 bedroom flat` (MAE `$30.79/wk`, median rent `$584/wk`).
- **Weakest segment:** `4 bedroom house` (MAE `$104.36/wk`, median rent `$880/wk`) — high unobserved variance from land size, school-zone prestige, and dwelling quality.
- **Spatial bias:** Model underpredicts `Southern Melbourne` (`+$44.82/wk`) and `Mornington Peninsula` (`+$34.49/wk`), and overpredicts `Outer Western Melbourne` (`-$43.73/wk`), likely reflecting unmeasured coastal amenity and housing-stock differences.

## Explainability & Limitations
- Top permutation-importance drivers on unseen suburbs: `property_type`, `bachelor_plus_share_pct`, `median_personal_inc_weekly`, `distance_deakin_burwood_km`, `tram_density_2km`, and `median_age`.
- **Non-causal:** SHAP and permutation importance measure predictive association; correlated demographic/spatial features share attribution.
- **Temporal lag:** ABS 2021 Census covariates precede Jun 2026 rental medians by ~5 years.
- **Proxy gap:** Transit stop counts do not capture timetable frequency or door-to-door journey time.

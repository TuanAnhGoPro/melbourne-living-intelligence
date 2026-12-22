# Methodology & Feature Definitions

## 1. Geographic & Temporal Alignment

Homes Victoria rental reports use **110 Greater Melbourne rental zones**, including **48 composite hyphenated zones** (e.g., `Albert Park-Middle Park-West St Kilda`, `Carlton-Parkville`). ABS 2021 Census tables are published at **Suburbs and Localities (SAL)** level.

- Every composite zone is split into constituent tokens, normalised (stripping `(Vic.)`, expanding `Mt` → `Mount`, mapping explicit aliases such as `CBD` → `Melbourne` and `East St Kilda` → `St Kilda East`), and audited in `data/processed/suburb_crosswalk.csv`.
- **109 / 110 zones** match cleanly. Additive variables (`population`, `area_sqkm`, age & labour-force counts) are summed; intensive medians (`median_household_inc_weekly`, `median_age`, coordinates) use **population-weighted averages**.
- **Spatial metrics** use `scipy.spatial.cKDTree` on local equirectangular km coordinates centred on Melbourne CBD (`-37.8136, 144.9631`). Raw train stop records include separate platforms, so stations are deduplicated by `STOP_NAME` before distance and density calculations.

## 2. Composite Living Indices (0–100)

All raw features are scaled using **winsorised min-max scaling (5th–95th percentile clipped to `[0, 100]`)** so extreme CBD values do not compress outer suburbs into a narrow band.

1. **Housing Affordability Proxy (`HA`)**:  
   `affordability_ratio_pct = (rent_all_weekly / median_household_inc_weekly) × 100`, inverted to `0–100` (lower burden = higher score).  
   *Caveat:* Reflects suburb-level median household income (2021) vs moving annual median rent (Jun 2026) — **not** individual renter budgets.
2. **Transport Accessibility Score (`TAS`)**:  
   Equal-weight baseline `(1/3 Train + 1/3 Tram + 1/3 Bus)`. Each mode combines 50% inverted `log1p(nearest_distance_km)` and 50% catchment density.
3. **Urban Amenities Proxy (`LS`)**:  
   Combines area-normalised school access (40%), inverted `log1p(distance_cbd_km)` (35%), and `log1p(pop_density_per_sqkm)` (25%). Clearly labelled as a public-amenity proxy because hospitality/retail POIs are excluded from the MVP.
4. **Local Labour-Market Proxy (`EO`)**:  
   Combines employment-to-population ratio (40%), labour-force participation (30%), and inverted unemployment rate (30%) from ABS 2021 Census Table G43.
5. **Overall Living Score (`OLS`)**:  
   Equal-weight baseline `0.25 HA + 0.25 TA + 0.25 LS + 0.25 EO`.

## 3. Sensitivity Analysis

Alternative preference profiles are compared to the equal-weight baseline via Spearman rank correlation (`ρ`), top-10 overlap, and mean absolute rank shift:

- `Balanced`: `ρ = 0.997`, top-10 overlap `9/10`, mean shift `1.6` places
- `Affordability-first`: `ρ = 0.933`, top-10 overlap `4/10`, mean shift `8.7` places
- `Transit-first`: `ρ = 0.980`, top-10 overlap `7/10`, mean shift `5.0` places
- `Amenities-first`: `ρ = 0.981`, top-10 overlap `8/10`, mean shift `4.7` places

Because an affordability-first profile changes 6 of the top 10 suburbs, the platform deliberately avoids presenting a single "best suburb" ranking.

## 4. Data Leakage Controls

- **Excluded features:** `rent_1y_ago`, `rent_5y_ago`, `census_median_rent_2021`, `affordability_ratio_pct`, `affordability_score`, and `overall_living_score`.
- **Group validation:** `GroupKFold(n_splits=5)` grouped by `zone_id` guarantees that no suburb appears in both train and validation folds across different property types.
- **Pipeline isolation:** All `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` steps are fitted inside `sklearn.pipeline.Pipeline` separately within each fold.

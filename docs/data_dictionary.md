# Data Dictionary

All processed tables live in `data/processed/`. Raw files downloaded from official portals are kept immutable under `data/raw/` with SHA-256 checksums recorded in `data/raw/source_manifest.json`.

## 1. Sources & Reference Periods

| Dataset | Publisher | Reference Period | Geographic Level | Licence |
|---|---|---|---|---|
| Moving Annual Rents by Suburb | Homes Victoria / DFFH (RTBA) | Mar 2000 – Jun 2026 | DFFH rental suburb zone | CC BY 4.0 |
| General Community Profile (G01, G02, G43) | Australian Bureau of Statistics | 2021 Census | Suburbs & Localities (SAL) | CC BY 4.0 |
| Public Transport Stops (GeoJSON) | PTV / Dept of Transport & Planning | Latest open snapshot | Point coordinates (WGS84) | CC BY 4.0 |
| School Locations | Dept of Education Victoria | 2025 | Point coordinates (WGS84) | CC BY 4.0 |
| Australian Postcodes & Centroids | `matthewproctor/australianpostcodes` | Community snapshot | Locality / Postcode | Verify upstream |
| ABS 2021 SAL Lookup | `publicdata.au` (ASGS Ed. 3) | 2021 | SAL code, name, area (km²) | CC BY 4.0 |

## 2. Primary Table: `suburb_features.parquet` (110 rows, grain = 1 row per rental zone)

| Column | Type | Unit | Description & Missing Policy |
|---|---|---|---|
| `zone_id` | str | ID | Stable snake-case key (e.g., `mel_carlton_parkville`) |
| `suburb_zone` | str | Name | Official Homes Victoria rental zone label |
| `region` | str | Category | Greater Melbourne region grouping (9 metro regions) |
| `is_composite_zone` | bool | Flag | `True` if zone combines 2+ hyphenated suburbs |
| `n_matched_sals` | int | Count | Number of constituent ABS 2021 SALs matched |
| `area_sqkm` | float | km² | Summed SAL land area |
| `population` | float | Persons | Summed ABS 2021 usual resident population |
| `centroid_lat`, `centroid_lon` | float | Degrees | Population-weighted centroid (`Lat_precise`/`Long_precise`) |
| `distance_cbd_km` | float | km | Haversine distance to Melbourne CBD (`-37.8136, 144.9631`) |
| `distance_deakin_burwood_km` | float | km | Haversine distance to Deakin Burwood (`-37.8473, 145.1149`) |
| `rent_all_weekly` | float | AUD/wk | Moving annual median rent, all properties (Jun 2026) |
| `rent_1br_flat_weekly` .. `rent_4br_house_weekly` | float | AUD/wk | Median weekly rent by property type (Jun 2026) |
| `median_household_inc_weekly` | float | AUD/wk | Population-weighted ABS 2021 median household income |
| `median_personal_inc_weekly` | float | AUD/wk | Population-weighted ABS 2021 median personal income |
| `employment_to_pop_pct` | float | % | Employed persons / population aged 15+ (ABS 2021) |
| `unemployment_rate_pct` | float | % | Unemployed / labour force total (ABS 2021) |
| `labour_force_participation_pct` | float | % | Labour force / population aged 15+ (ABS 2021) |
| `bachelor_plus_share_pct` | float | % | Bachelor degree or higher / population aged 15+ |
| `nearest_train_km`, `nearest_tram_km`, `nearest_bus_km` | float | km | Planar KDTree distance to nearest stop by mode |
| `train_density_3km`, `tram_density_2km`, `bus_density_1_5km` | float | stops/km² | Catchment stop density around centroid |
| `nearest_school_km`, `schools_per_sqkm_3km` | float | km, /km² | Distance and density of open Victorian schools (2025) |
| `affordability_ratio_pct` | float | % | **Proxy**: `rent_all_weekly / median_household_inc_weekly × 100` |
| `affordability_score` | float | 0–100 | Inverted winsorised min-max of `affordability_ratio_pct` |
| `transport_score` | float | 0–100 | Equal-weight average of train, tram, and bus access scores |
| `lifestyle_score` | float | 0–100 | **Proxy**: weighted school access (40%), CBD proximity (35%), density (25%) |
| `employment_score` | float | 0–100 | **Proxy**: emp/pop (40%), participation (30%), inv. unemployment (30%) |
| `overall_living_score` | float | 0–100 | Equal-weight baseline average of the 4 pillar scores |

> **Unmatched zone note:** `Yarra Ranges` is an LGA-level grouping rather than a single ABS 2021 SAL locality, so it is retained in `rental_history.parquet` and flagged as unmatched (`n_matched_sals = 0`) in `suburb_crosswalk.csv`.

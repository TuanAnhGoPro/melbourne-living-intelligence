"""Build engineered features, composite sub-indices, and sensitivity checks.

Each composite index is scaled to 0-100 where higher values always represent a
more favourable indicator on that dimension (e.g., affordability ratio is inverted).
To avoid letting extreme CBD values compress outer suburbs into a narrow band,
we use winsorised min-max scaling (5th to 95th percentile, clipped to [0, 100])
for heavily skewed spatial features.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DEFAULT_LIVING_WEIGHTS, PROCESSED_DIR, PROFILE_WEIGHTS, ensure_directories


def winsorized_minmax_score(
    series: pd.Series,
    higher_is_better: bool = True,
    low_q: float = 0.05,
    high_q: float = 0.95,
) -> pd.Series:
    """Scale a numeric Series to [0, 100] with quantile clipping against extreme outliers."""
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)

    lo = float(valid.quantile(low_q))
    hi = float(valid.quantile(high_q))
    if hi <= lo:
        return pd.Series(50.0, index=series.index, dtype=float).where(s.notna(), np.nan)

    scaled = ((s.clip(lower=lo, upper=hi) - lo) / (hi - lo)) * 100.0
    if not higher_is_better:
        scaled = 100.0 - scaled
    return scaled


def weighted_row_average(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Compute a weighted mean across columns while re-normalising when a component is NaN."""
    cols = list(weights.keys())
    w_arr = np.array([weights[c] for c in cols], dtype=float)
    values = df[cols].to_numpy(dtype=float)

    valid_mask = ~np.isnan(values)
    weighted_sum = np.nansum(values * w_arr, axis=1)
    weight_denom = (valid_mask * w_arr).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(weight_denom > 0, weighted_sum / weight_denom, np.nan)
    return pd.Series(result, index=df.index, dtype=float)


def compute_composite_features(
    suburb_info: pd.DataFrame,
    rental_latest: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build zone-level and property-type-level modelling & feature tables."""
    # Pivot latest rental medians so each zone has All-properties rent + 1br/2br/3br columns
    rent_pivot = (
        rental_latest.pivot_table(
            index="zone_id",
            columns="property_type",
            values="median_rent_weekly",
            aggfunc="first",
        )
        .rename(
            columns={
                "All properties": "rent_all_weekly",
                "1 bedroom flat": "rent_1br_flat_weekly",
                "2 bedroom flat": "rent_2br_flat_weekly",
                "3 bedroom flat": "rent_3br_flat_weekly",
                "2 bedroom house": "rent_2br_house_weekly",
                "3 bedroom house": "rent_3br_house_weekly",
                "4 bedroom house": "rent_4br_house_weekly",
            }
        )
        .reset_index()
    )

    all_growth = (
        rental_latest[rental_latest["property_type"] == "All properties"][
            ["zone_id", "lease_count", "rent_growth_1y_pct", "rent_growth_5y_pct", "reference_period"]
        ]
        .rename(columns={"lease_count": "all_lease_count"})
    )

    df = (
        suburb_info.merge(rent_pivot, on="zone_id", how="left")
        .merge(all_growth, on="zone_id", how="left")
    )

    # 1. Housing Affordability Ratio (suburb-level rent-to-income proxy)
    inc_safe = df["median_household_inc_weekly"].replace(0, np.nan)
    df["affordability_ratio_pct"] = (df["rent_all_weekly"] / inc_safe) * 100.0
    # Lower rent-to-income ratio means better affordability
    df["affordability_score"] = winsorized_minmax_score(df["affordability_ratio_pct"], higher_is_better=False)

    # Log-transformed distance features reduce right-skew for linear models and scoring
    df["log_distance_cbd_km"] = np.log1p(df["distance_cbd_km"].clip(lower=0))
    df["log_pop_density"] = np.log1p(df["pop_density_per_sqkm"].clip(lower=0))
    df["log_rent_all"] = np.log(df["rent_all_weekly"].where(df["rent_all_weekly"] > 0))

    # 2. Transport Accessibility Score (equal-weight baseline across Train, Tram, Bus)
    df["train_access_score"] = 0.5 * winsorized_minmax_score(
        np.log1p(df["nearest_train_km"]), higher_is_better=False
    ) + 0.5 * winsorized_minmax_score(df["train_density_3km"], higher_is_better=True)

    df["tram_access_score"] = 0.5 * winsorized_minmax_score(
        np.log1p(df["nearest_tram_km"]), higher_is_better=False
    ) + 0.5 * winsorized_minmax_score(df["tram_density_2km"], higher_is_better=True)

    df["bus_access_score"] = 0.5 * winsorized_minmax_score(
        np.log1p(df["nearest_bus_km"]), higher_is_better=False
    ) + 0.5 * winsorized_minmax_score(df["bus_density_1_5km"], higher_is_better=True)

    # Baseline uses equal weights (1/3 each) as specified in the project blueprint
    df["transport_score"] = weighted_row_average(
        df,
        {"train_access_score": 1 / 3, "tram_access_score": 1 / 3, "bus_access_score": 1 / 3},
    )

    # 3. Lifestyle & Urban Amenity Access Proxy
    # Honest proxy combining observed school access, urban density, and CBD proximity
    df["school_access_score"] = 0.5 * winsorized_minmax_score(
        np.log1p(df["nearest_school_km"]), higher_is_better=False
    ) + 0.5 * winsorized_minmax_score(df["schools_per_sqkm_3km"], higher_is_better=True)
    df["cbd_proximity_score"] = winsorized_minmax_score(df["log_distance_cbd_km"], higher_is_better=False)
    df["urban_density_score"] = winsorized_minmax_score(df["log_pop_density"], higher_is_better=True)

    df["lifestyle_score"] = weighted_row_average(
        df,
        {"school_access_score": 0.40, "cbd_proximity_score": 0.35, "urban_density_score": 0.25},
    )

    # 4. Employment Opportunity Proxy (local labour-market strength from ABS 2021)
    df["emp_pop_score"] = winsorized_minmax_score(df["employment_to_pop_pct"], higher_is_better=True)
    df["lf_part_score"] = winsorized_minmax_score(df["labour_force_participation_pct"], higher_is_better=True)
    df["unemp_inv_score"] = winsorized_minmax_score(df["unemployment_rate_pct"], higher_is_better=False)

    df["employment_score"] = weighted_row_average(
        df,
        {"emp_pop_score": 0.40, "lf_part_score": 0.30, "unemp_inv_score": 0.30},
    )

    # 5. Overall Living Score (baseline = equal weights across the 4 pillars)
    pillar_weights = {
        "affordability_score": DEFAULT_LIVING_WEIGHTS["affordability"],
        "transport_score": DEFAULT_LIVING_WEIGHTS["transport"],
        "lifestyle_score": DEFAULT_LIVING_WEIGHTS["lifestyle"],
        "employment_score": DEFAULT_LIVING_WEIGHTS["employment"],
    }
    df["overall_living_score"] = weighted_row_average(df, pillar_weights)

    # Record how many of the 4 pillars are non-null as a basic completeness flag
    pillar_cols = list(pillar_weights.keys())
    df["feature_completeness_pct"] = df[pillar_cols].notna().mean(axis=1) * 100.0

    # Property-type modelling table (one row per suburb_zone x specific property type)
    prop_latest = rental_latest[rental_latest["property_type"] != "All properties"].copy()
    suburb_feature_cols = [
        "zone_id",
        "suburb_zone",
        "region",
        "postcode",
        "centroid_lat",
        "centroid_lon",
        "area_sqkm",
        "population",
        "pop_density_per_sqkm",
        "log_pop_density",
        "distance_cbd_km",
        "log_distance_cbd_km",
        "distance_deakin_burwood_km",
        "median_age",
        "median_personal_inc_weekly",
        "median_household_inc_weekly",
        "median_mortgage_monthly",
        "avg_household_size",
        "share_age_20_34_pct",
        "share_age_0_19_pct",
        "share_age_65_plus_pct",
        "share_born_overseas_pct",
        "employment_to_pop_pct",
        "unemployment_rate_pct",
        "labour_force_participation_pct",
        "bachelor_plus_share_pct",
        "mobility_1y_pct",
        "nearest_train_km",
        "train_stops_near",
        "train_stops_wide",
        "train_density_3km",
        "nearest_tram_km",
        "tram_stops_near",
        "tram_stops_wide",
        "tram_density_2km",
        "nearest_bus_km",
        "bus_stops_near",
        "bus_stops_wide",
        "bus_density_1_5km",
        "nearest_school_km",
        "schools_within_2km",
        "schools_within_3km",
        "schools_per_sqkm_3km",
        "train_access_score",
        "tram_access_score",
        "bus_access_score",
        "transport_score",
        "school_access_score",
        "cbd_proximity_score",
        "urban_density_score",
        "lifestyle_score",
        "employment_score",
    ]
    model_table = prop_latest.merge(df[suburb_feature_cols], on=["zone_id", "suburb_zone", "region"], how="inner")
    model_table = model_table.dropna(subset=["median_rent_weekly"]).reset_index(drop=True)

    return df.sort_values("overall_living_score", ascending=False).reset_index(drop=True), model_table


def run_sensitivity_analysis(features_df: pd.DataFrame) -> dict[str, Any]:
    """Compare suburb rankings against the equal-weight baseline under alternate profiles."""
    complete = features_df.dropna(
        subset=["affordability_score", "transport_score", "lifestyle_score", "employment_score"]
    ).copy()
    baseline_score = complete["overall_living_score"]
    baseline_top10 = set(complete.nlargest(10, "overall_living_score")["suburb_zone"])

    results: dict[str, Any] = {
        "n_suburbs_evaluated": int(len(complete)),
        "baseline_weights": DEFAULT_LIVING_WEIGHTS,
        "profiles": {},
    }

    for profile_name, w in PROFILE_WEIGHTS.items():
        alt_score = weighted_row_average(
            complete,
            {
                "affordability_score": w["affordability"],
                "transport_score": w["transport"],
                "lifestyle_score": w["lifestyle"],
                "employment_score": w["employment"],
            },
        )
        rho, pval = spearmanr(baseline_score, alt_score)
        alt_top10 = set(complete.assign(_s=alt_score).nlargest(10, "_s")["suburb_zone"])
        overlap = len(baseline_top10.intersection(alt_top10))

        # Mean absolute rank shift measures how volatile rankings are to weights
        rank_base = baseline_score.rank(ascending=False)
        rank_alt = alt_score.rank(ascending=False)
        mean_abs_shift = float((rank_base - rank_alt).abs().mean())

        results["profiles"][profile_name] = {
            "weights": w,
            "spearman_rho_vs_baseline": round(float(rho), 4),
            "p_value": float(pval),
            "top10_overlap_count": int(overlap),
            "mean_abs_rank_shift": round(mean_abs_shift, 2),
        }

    # Also test transport sub-index weight sensitivity (equal vs rail-heavy)
    rail_heavy = weighted_row_average(
        complete, {"train_access_score": 0.55, "tram_access_score": 0.30, "bus_access_score": 0.15}
    )
    rho_tas, _ = spearmanr(complete["transport_score"], rail_heavy)
    results["transport_rail_heavy_vs_equal_rho"] = round(float(rho_tas), 4)
    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    return results


def main() -> None:
    """Compute and save feature tables plus weight sensitivity summary."""
    ensure_directories()
    suburb_info = pd.read_parquet(PROCESSED_DIR / "suburb_info.parquet")
    rental_latest = pd.read_parquet(PROCESSED_DIR / "rental_latest.parquet")

    features_df, model_table = compute_composite_features(suburb_info, rental_latest)
    features_df.to_parquet(PROCESSED_DIR / "suburb_features.parquet", index=False)
    model_table.to_parquet(PROCESSED_DIR / "rental_model_table.parquet", index=False)

    sensitivity = run_sensitivity_analysis(features_df)
    sens_path = PROCESSED_DIR / "sensitivity_summary.json"
    sens_path.write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")

    print(
        f"[features] Built suburb_features ({len(features_df)} zones, {features_df.shape[1]} cols) "
        f"and rental_model_table ({len(model_table)} rows)"
    )
    print("[features] Sensitivity vs equal-weight baseline:")
    for name, stats in sensitivity["profiles"].items():
        print(
            f"  - {name:20s}: rho={stats['spearman_rho_vs_baseline']:.3f}, "
            f"top10_overlap={stats['top10_overlap_count']}/10, "
            f"mean_rank_shift={stats['mean_abs_rank_shift']:.1f}"
        )


if __name__ == "__main__":
    main()

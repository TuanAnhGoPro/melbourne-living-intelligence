"""Clean, harmonise, and integrate all Melbourne Living Intelligence datasets.

Produces tidy processed tables under data/processed/:
- suburb_crosswalk.csv     : Audit trail mapping DFFH rental zones to ABS 2021 SAL codes
- suburb_info.parquet      : Zone-level demographics, socioeconomic stats, spatial metrics
- rental_history.parquet   : Quarterly moving annual median rent (2000 - Jun 2026)
- rental_latest.parquet    : Latest period snapshot with 1-year and 5-year rent growth
- transport_stops.parquet  : Deduplicated PTV stops within Greater Melbourne
- schools.parquet          : Open Victorian schools within Greater Melbourne
- cleaning_report.json     : Data quality, coverage, and temporal-alignment summary
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
from scipy.spatial import cKDTree

from src.config import (
    DEAKIN_BURWOOD,
    EXTERNAL_DIR,
    MELBOURNE_CBD,
    PROCESSED_DIR,
    RAW_DIR,
    ensure_directories,
)

# Greater Melbourne region groupings used in Homes Victoria / DFFH rental reports
METRO_REGIONS = {
    "Inner Melbourne",
    "Inner Eastern Melbourne",
    "Southern Melbourne",
    "Outer Western Melbourne",
    "North Western Melbourne",
    "North Eastern Melbourne",
    "Outer Eastern Melbourne",
    "South Eastern Melbourne",
    "Mornington Peninsula",
}

PROPERTY_TYPE_SHEETS = [
    "1 bedroom flat",
    "2 bedroom flat",
    "3 bedroom flat",
    "2 bedroom house",
    "3 bedroom house",
    "4 bedroom house",
    "All properties",
]

# Explicit name aliases for DFFH rental zone tokens that differ from ABS SAL 2021 names
TOKEN_ALIASES = {
    "cbd": "melbourne",
    "st kilda rd": "melbourne",
    "west st kilda": "st kilda west",
    "east st kilda": "st kilda east",
    "east hawthorn": "hawthorn east",
    "west brunswick": "brunswick west",
    "east brunswick": "brunswick east",
    "north carlton": "carlton north",
    "south yarra": "south yarra",
    "mt eliza": "mount eliza",
    "mt martha": "mount martha",
    "mt waverley": "mount waverley",
    "mt evelyn": "mount evelyn",
    "mt dandenong": "mount dandenong",
    "st albans": "st albans",
    "st kilda": "st kilda",
    "upper ferntree gully": "upper ferntree gully",
    "port melbourne": "port melbourne",
}

# Approximate Greater Melbourne bounding box for filtering point datasets
MELB_BBOX = {"lat_min": -38.65, "lat_max": -37.35, "lon_min": 144.30, "lon_max": 145.90}

# Equirectangular projection scale factors around Melbourne latitude (-37.81 deg)
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.0 * math.cos(math.radians(-37.8136))


def normalize_name(name: str) -> str:
    """Standardise suburb names for robust cross-source matching."""
    text = str(name).lower().strip()
    text = re.sub(r"\s*\(vic\.?\)\s*$", "", text)
    text = re.sub(r"\s*\(melb\.?\)\s*$", "", text)
    text = re.sub(r"^mt\.?\s+", "mount ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return TOKEN_ALIASES.get(text, text)


def make_zone_id(suburb_zone: str) -> str:
    """Generate a stable snake-case identifier for a rental suburb zone."""
    slug = re.sub(r"[^a-z0-9]+", "_", suburb_zone.lower()).strip("_")
    return f"mel_{slug}"


def haversine_km(lat1: np.ndarray | float, lon1: np.ndarray | float, lat2: float, lon2: float) -> np.ndarray:
    """Great-circle distance in kilometres using the Haversine formula."""
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = np.radians(lat2 - np.asarray(lat1))
    dlambda = np.radians(lon2 - np.asarray(lon1))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * math.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_local_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Convert WGS84 coordinates into local planar km coordinates for fast KDTree queries."""
    return np.column_stack([(lon - MELBOURNE_CBD[1]) * KM_PER_DEG_LON, (lat - MELBOURNE_CBD[0]) * KM_PER_DEG_LAT])


def parse_rental_workbook(xlsx_path: Path) -> pd.DataFrame:
    """Parse all property-type sheets from the DFFH quarterly rental workbook into long format."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    records: list[dict[str, Any]] = []

    for sheet_name in PROPERTY_TYPE_SHEETS:
        if sheet_name not in wb.sheetnames:
            continue
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if len(rows) < 4:
            continue

        date_row = rows[1]
        metric_row = rows[2]

        # Build column pairs mapping quarter string -> (count_col_idx, median_col_idx)
        period_cols: dict[str, list[int | None]] = {}
        for col_idx in range(2, len(date_row)):
            period_label = date_row[col_idx]
            metric_label = metric_row[col_idx]
            if period_label is None or metric_label is None:
                continue
            period_str = str(period_label).strip()
            metric_str = str(metric_label).strip().lower()
            if period_str not in period_cols:
                period_cols[period_str] = [None, None]
            if "count" in metric_str:
                period_cols[period_str][0] = col_idx
            elif "median" in metric_str:
                period_cols[period_str][1] = col_idx

        current_region: str | None = None
        for row in rows[3:]:
            if row[0] is not None and str(row[0]).strip():
                current_region = str(row[0]).strip()
            if current_region not in METRO_REGIONS:
                continue
            suburb_val = row[1]
            if suburb_val is None:
                continue
            suburb_zone = str(suburb_val).strip()
            if not suburb_zone or "group total" in suburb_zone.lower():
                continue

            zone_id = make_zone_id(suburb_zone)
            for period_str, (cnt_idx, med_idx) in period_cols.items():
                raw_cnt = row[cnt_idx] if cnt_idx is not None and cnt_idx < len(row) else None
                raw_med = row[med_idx] if med_idx is not None and med_idx < len(row) else None

                # DFFH uses '-' for suppressed/insufficient sample cells
                cnt = pd.to_numeric(raw_cnt, errors="coerce")
                med = pd.to_numeric(raw_med, errors="coerce")
                if pd.isna(cnt) and pd.isna(med):
                    continue
                records.append(
                    {
                        "zone_id": zone_id,
                        "suburb_zone": suburb_zone,
                        "region": current_region,
                        "property_type": sheet_name,
                        "period": period_str,
                        "lease_count": float(cnt) if pd.notna(cnt) else np.nan,
                        "median_rent_weekly": float(med) if pd.notna(med) else np.nan,
                    }
                )

    wb.close()
    df = pd.DataFrame(records)
    df["period_date"] = pd.to_datetime(df["period"], format="%b %Y", errors="coerce")
    df = df.dropna(subset=["period_date"]).sort_values(["suburb_zone", "property_type", "period_date"]).reset_index(drop=True)
    return df


def build_rental_latest(rental_history: pd.DataFrame) -> pd.DataFrame:
    """Create the latest-period rental snapshot enriched with 1y and 5y YoY growth."""
    latest_date = rental_history["period_date"].max()
    latest_period = rental_history.loc[rental_history["period_date"] == latest_date, "period"].iloc[0]

    prev_1y_date = latest_date - pd.DateOffset(years=1)
    prev_5y_date = latest_date - pd.DateOffset(years=5)

    latest = rental_history[rental_history["period_date"] == latest_date].copy()
    y1 = (
        rental_history[rental_history["period_date"] == prev_1y_date][
            ["zone_id", "property_type", "median_rent_weekly"]
        ]
        .rename(columns={"median_rent_weekly": "rent_1y_ago"})
    )
    y5 = (
        rental_history[rental_history["period_date"] == prev_5y_date][
            ["zone_id", "property_type", "median_rent_weekly"]
        ]
        .rename(columns={"median_rent_weekly": "rent_5y_ago"})
    )

    out = latest.merge(y1, on=["zone_id", "property_type"], how="left").merge(
        y5, on=["zone_id", "property_type"], how="left"
    )
    out["rent_growth_1y_pct"] = (
        (out["median_rent_weekly"] - out["rent_1y_ago"]) / out["rent_1y_ago"] * 100.0
    )
    out["rent_growth_5y_pct"] = (
        (out["median_rent_weekly"] - out["rent_5y_ago"]) / out["rent_5y_ago"] * 100.0
    )
    out["reference_period"] = latest_period
    return out.reset_index(drop=True)


def load_abs_and_centroids() -> pd.DataFrame:
    """Load ABS 2021 Census SAL tables and join precise suburb centroids & postcodes."""
    abs_dir = RAW_DIR / "abs_2021_sal_vic"

    sal_lookup = pd.read_csv(EXTERNAL_DIR / "abs_sal_2021_lookup.csv", dtype={"sal_2021_code": str})
    sal_lookup = sal_lookup[sal_lookup["state_name"] == "Victoria"].copy()
    sal_lookup["SAL_CODE_2021"] = "SAL" + sal_lookup["sal_2021_code"].str.strip()
    sal_lookup["name_norm"] = sal_lookup["sal_2021_name"].map(normalize_name)

    g01 = pd.read_csv(abs_dir / "2021Census_G01_VIC_SAL.csv")
    g02 = pd.read_csv(abs_dir / "2021Census_G02_VIC_SAL.csv")
    g43 = pd.read_csv(abs_dir / "2021Census_G43_VIC_SAL.csv")

    # Compute derived demographic totals at SAL level before merging
    g01_sel = pd.DataFrame(
        {
            "SAL_CODE_2021": g01["SAL_CODE_2021"],
            "population": g01["Tot_P_P"],
            "pop_age_20_34": g01["Age_20_24_yr_P"] + g01["Age_25_34_yr_P"],
            "pop_age_0_19": g01["Age_0_4_yr_P"] + g01["Age_5_14_yr_P"] + g01["Age_15_19_yr_P"],
            "pop_age_65_plus": g01["Age_65_74_yr_P"] + g01["Age_75_84_yr_P"] + g01["Age_85ov_P"],
            "born_overseas": g01["Birthplace_Elsewhere_P"],
        }
    )

    g02_sel = g02[
        [
            "SAL_CODE_2021",
            "Median_age_persons",
            "Median_tot_prsnl_inc_weekly",
            "Median_tot_hhd_inc_weekly",
            "Median_rent_weekly",
            "Median_mortgage_repay_monthly",
            "Average_household_size",
        ]
    ].rename(
        columns={
            "Median_age_persons": "median_age",
            "Median_tot_prsnl_inc_weekly": "median_personal_inc_weekly",
            "Median_tot_hhd_inc_weekly": "median_household_inc_weekly",
            "Median_rent_weekly": "census_median_rent_2021",
            "Median_mortgage_repay_monthly": "median_mortgage_monthly",
            "Average_household_size": "avg_household_size",
        }
    )

    g43_sel = pd.DataFrame(
        {
            "SAL_CODE_2021": g43["SAL_CODE_2021"],
            "pop_15_plus": g43["P_15_yrs_over_P"],
            "employed_total": (
                g43["lfs_Emplyed_wrked_full_time_P"]
                + g43["lfs_Emplyed_wrked_part_time_P"]
                + g43["lfs_Employed_away_from_work_P"]
            ),
            "unemployed_total": g43["lfs_Unmplyed_lookng_for_wrk_P"],
            "labour_force_total": g43["lfs_Tot_LF_P"],
            "bachelor_plus_total": (
                g43["non_sch_qual_PostGrad_Dgre_P"]
                + g43["non_sch_qual_Gr_Dip_Gr_Crt_P"]
                + g43["non_sch_qual_Bchelr_Degree_P"]
            ),
            "moved_diff_addr_1y": g43["Migtn_Lvd_Diff_add_1_yr_ago_P"],
            "same_addr_1y": g43["Migtn_Lvd_same_add_1_yr_ago_P"],
        }
    )

    sal = (
        sal_lookup[["SAL_CODE_2021", "sal_2021_name", "name_norm", "area_sqkm"]]
        .merge(g01_sel, on="SAL_CODE_2021", how="left")
        .merge(g02_sel, on="SAL_CODE_2021", how="left")
        .merge(g43_sel, on="SAL_CODE_2021", how="left")
    )

    # Prefer Lat_precise / Long_precise because standard lat/long can collapse to delivery centres
    pc = pd.read_csv(EXTERNAL_DIR / "australian_postcodes.csv", low_memory=False)
    pc = pc[pc["state"] == "VIC"].copy()
    pc["lat_use"] = pc["Lat_precise"].fillna(pc["lat"])
    pc["lon_use"] = pc["Long_precise"].fillna(pc["long"])
    pc["name_norm"] = pc["locality"].map(normalize_name)
    pc = pc.dropna(subset=["lat_use", "lon_use"])

    # Prefer Delivery Area entries over PO Box rows when deduplicating locality names
    pc["is_delivery"] = (pc["type"].astype(str).str.lower() == "delivery area").astype(int)
    pc_dedup = (
        pc.sort_values(["is_delivery", "id"], ascending=[False, True])
        .drop_duplicates(subset=["name_norm"])
        [["name_norm", "postcode", "lat_use", "lon_use", "SA3_NAME_2021", "lgaregion"]]
        .rename(columns={"lat_use": "lat", "lon_use": "lon", "SA3_NAME_2021": "sa3_name", "lgaregion": "lga_name"})
    )

    sal = sal.merge(pc_dedup, on="name_norm", how="left")

    # Keep the largest-population entry if two SAL records normalize to the same token
    sal = sal.sort_values("population", ascending=False).drop_duplicates(subset=["name_norm"]).reset_index(drop=True)
    return sal


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Compute population-weighted mean while safely ignoring NaNs and zero-weight rows."""
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))


def load_ptv_stops() -> pd.DataFrame:
    """Load, filter, and deduplicate PTV public transport stops for Greater Melbourne."""
    raw = json.loads((RAW_DIR / "ptv_stops.geojson").read_text(encoding="utf-8"))
    rows = []
    for feat in raw.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        lon, lat = geom["coordinates"][:2]
        if not (
            MELB_BBOX["lat_min"] <= lat <= MELB_BBOX["lat_max"]
            and MELB_BBOX["lon_min"] <= lon <= MELB_BBOX["lon_max"]
        ):
            continue
        props = feat.get("properties") or {}
        raw_mode = str(props.get("MODE", "")).upper().strip()
        if "TRAIN" in raw_mode:
            mode_group = "train"
        elif "TRAM" in raw_mode:
            mode_group = "tram"
        elif "BUS" in raw_mode:
            mode_group = "bus"
        else:
            continue

        rows.append(
            {
                "stop_id": str(props.get("STOP_ID", "")),
                "stop_name": str(props.get("STOP_NAME", "")).strip(),
                "raw_mode": raw_mode,
                "mode": mode_group,
                "lat": float(lat),
                "lon": float(lon),
            }
        )

    stops = pd.DataFrame(rows)
    # Train stations appear once per platform in the raw feed; collapse to unique station locations
    trains = (
        stops[stops["mode"] == "train"]
        .groupby("stop_name", as_index=False)
        .agg({"stop_id": "first", "raw_mode": "first", "mode": "first", "lat": "mean", "lon": "mean"})
    )
    # Trams and buses are kept per stop coordinates rounded to ~11m to drop duplicate stop markers
    others = stops[stops["mode"] != "train"].copy()
    others["lat_r"] = others["lat"].round(4)
    others["lon_r"] = others["lon"].round(4)
    others = others.drop_duplicates(subset=["mode", "stop_name", "lat_r", "lon_r"]).drop(columns=["lat_r", "lon_r"])

    cleaned = pd.concat([trains, others], ignore_index=True)
    return cleaned.reset_index(drop=True)


def load_schools() -> pd.DataFrame:
    """Load active Victorian schools inside Greater Melbourne."""
    df = pd.read_csv(RAW_DIR / "vic_schools.csv", encoding="utf-8-sig")
    df = df[df["School_Status"] == "O"].copy()
    df["lon"] = pd.to_numeric(df["X"], errors="coerce")
    df["lat"] = pd.to_numeric(df["Y"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    df = df[
        (df["lat"].between(MELB_BBOX["lat_min"], MELB_BBOX["lat_max"]))
        & (df["lon"].between(MELB_BBOX["lon_min"], MELB_BBOX["lon_max"]))
    ].copy()

    keep_cols = {
        "School_No": "school_id",
        "School_Name": "school_name",
        "Education_Sector": "sector",
        "School_Type": "school_type",
        "Address_Town": "suburb",
        "Address_Postcode": "postcode",
        "LGA_Name": "lga_name",
        "lat": "lat",
        "lon": "lon",
    }
    out = df[list(keep_cols.keys())].rename(columns=keep_cols).reset_index(drop=True)
    return out


def compute_spatial_metrics(
    suburbs: pd.DataFrame, stops: pd.DataFrame, schools: pd.DataFrame
) -> pd.DataFrame:
    """Compute proximity and catchment density metrics using planar KDTree search."""
    valid_mask = suburbs["centroid_lat"].notna() & suburbs["centroid_lon"].notna()
    coords_sub = to_local_km(
        suburbs.loc[valid_mask, "centroid_lat"].to_numpy(),
        suburbs.loc[valid_mask, "centroid_lon"].to_numpy(),
    )

    result = suburbs.copy()
    result["distance_cbd_km"] = np.nan
    result["distance_deakin_burwood_km"] = np.nan
    result.loc[valid_mask, "distance_cbd_km"] = haversine_km(
        suburbs.loc[valid_mask, "centroid_lat"].to_numpy(),
        suburbs.loc[valid_mask, "centroid_lon"].to_numpy(),
        MELBOURNE_CBD[0],
        MELBOURNE_CBD[1],
    )
    result.loc[valid_mask, "distance_deakin_burwood_km"] = haversine_km(
        suburbs.loc[valid_mask, "centroid_lat"].to_numpy(),
        suburbs.loc[valid_mask, "centroid_lon"].to_numpy(),
        DEAKIN_BURWOOD[0],
        DEAKIN_BURWOOD[1],
    )

    # Transit proximity and catchment counts per mode
    mode_radii = {"train": (1.5, 3.0), "tram": (1.0, 2.0), "bus": (0.8, 1.5)}
    for mode, (r_near, r_wide) in mode_radii.items():
        subset = stops[stops["mode"] == mode]
        tree = cKDTree(to_local_km(subset["lat"].to_numpy(), subset["lon"].to_numpy()))
        dists, _ = tree.query(coords_sub, k=1)
        counts_near = [len(idx) for idx in tree.query_ball_point(coords_sub, r=r_near)]
        counts_wide = [len(idx) for idx in tree.query_ball_point(coords_sub, r=r_wide)]

        result[f"nearest_{mode}_km"] = np.nan
        result[f"{mode}_stops_near"] = np.nan
        result[f"{mode}_stops_wide"] = np.nan
        result.loc[valid_mask, f"nearest_{mode}_km"] = dists
        result.loc[valid_mask, f"{mode}_stops_near"] = counts_near
        result.loc[valid_mask, f"{mode}_stops_wide"] = counts_wide

    # School access metrics (used as an observable public-amenity proxy)
    school_tree = cKDTree(to_local_km(schools["lat"].to_numpy(), schools["lon"].to_numpy()))
    s_dists, _ = school_tree.query(coords_sub, k=1)
    s_counts_2km = [len(idx) for idx in school_tree.query_ball_point(coords_sub, r=2.0)]
    s_counts_3km = [len(idx) for idx in school_tree.query_ball_point(coords_sub, r=3.0)]

    result["nearest_school_km"] = np.nan
    result["schools_within_2km"] = np.nan
    result["schools_within_3km"] = np.nan
    result.loc[valid_mask, "nearest_school_km"] = s_dists
    result.loc[valid_mask, "schools_within_2km"] = s_counts_2km
    result.loc[valid_mask, "schools_within_3km"] = s_counts_3km

    # Density per sq km for area-normalised comparisons (avoiding raw count bias)
    area_safe = result["area_sqkm"].replace(0, np.nan)
    result["pop_density_per_sqkm"] = result["population"] / area_safe
    result["schools_per_sqkm_3km"] = result["schools_within_3km"] / (math.pi * 3.0**2)
    result["train_density_3km"] = result["train_stops_wide"] / (math.pi * 3.0**2)
    result["tram_density_2km"] = result["tram_stops_wide"] / (math.pi * 2.0**2)
    result["bus_density_1_5km"] = result["bus_stops_wide"] / (math.pi * 1.5**2)

    return result


def build_suburb_table(rental_history: pd.DataFrame, sal_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate ABS 2021 SAL records up to each Homes Victoria rental suburb zone."""
    zones = (
        rental_history[["zone_id", "suburb_zone", "region"]]
        .drop_duplicates()
        .sort_values(["region", "suburb_zone"])
        .reset_index(drop=True)
    )

    sal_by_norm = sal_df.set_index("name_norm")
    crosswalk_rows: list[dict[str, Any]] = []
    suburb_rows: list[dict[str, Any]] = []

    for row in zones.itertuples(index=False):
        tokens = [t.strip() for t in row.suburb_zone.split("-") if t.strip()]
        matched_records = []
        seen_codes: set[str] = set()

        for tok in tokens:
            norm = normalize_name(tok)
            if norm in sal_by_norm.index:
                rec = sal_by_norm.loc[norm]
                sal_code = rec["SAL_CODE_2021"]
                if sal_code not in seen_codes:
                    seen_codes.add(sal_code)
                    matched_records.append(rec)
                crosswalk_rows.append(
                    {
                        "zone_id": row.zone_id,
                        "suburb_zone": row.suburb_zone,
                        "raw_token": tok,
                        "normalized_token": norm,
                        "sal_code_2021": sal_code,
                        "sal_name_2021": rec["sal_2021_name"],
                        "matched": True,
                    }
                )
            else:
                crosswalk_rows.append(
                    {
                        "zone_id": row.zone_id,
                        "suburb_zone": row.suburb_zone,
                        "raw_token": tok,
                        "normalized_token": norm,
                        "sal_code_2021": None,
                        "sal_name_2021": None,
                        "matched": False,
                    }
                )

        if not matched_records:
            suburb_rows.append(
                {
                    "zone_id": row.zone_id,
                    "suburb_zone": row.suburb_zone,
                    "region": row.region,
                    "n_matched_sals": 0,
                    "n_expected_tokens": len(tokens),
                    "is_composite_zone": len(tokens) > 1,
                }
            )
            continue

        mdf = pd.DataFrame(matched_records)
        weights = pd.to_numeric(mdf["population"], errors="coerce").fillna(0.0)
        tot_pop = float(weights.sum())
        tot_15p = float(mdf["pop_15_plus"].sum())
        tot_lf = float(mdf["labour_force_total"].sum())
        tot_emp = float(mdf["employed_total"].sum())
        tot_unemp = float(mdf["unemployed_total"].sum())
        tot_mob = float((mdf["moved_diff_addr_1y"] + mdf["same_addr_1y"]).sum())

        # Population-weighted centroid; fall back to simple mean if coords lack population
        lat_w = weighted_mean(mdf["lat"], weights)
        lon_w = weighted_mean(mdf["lon"], weights)
        if math.isnan(lat_w):
            lat_w = float(mdf["lat"].mean())
            lon_w = float(mdf["lon"].mean())

        # Pick primary postcode / LGA / SA3 from the largest constituent suburb
        largest = mdf.sort_values("population", ascending=False).iloc[0]

        suburb_rows.append(
            {
                "zone_id": row.zone_id,
                "suburb_zone": row.suburb_zone,
                "region": row.region,
                "postcode": str(int(largest["postcode"])) if pd.notna(largest["postcode"]) else None,
                "lga_name": largest["lga_name"] if pd.notna(largest["lga_name"]) else None,
                "sa3_name": largest["sa3_name"] if pd.notna(largest["sa3_name"]) else None,
                "n_matched_sals": len(mdf),
                "n_expected_tokens": len(tokens),
                "is_composite_zone": len(tokens) > 1,
                "area_sqkm": float(mdf["area_sqkm"].sum()),
                "population": tot_pop,
                "centroid_lat": lat_w,
                "centroid_lon": lon_w,
                "median_age": weighted_mean(mdf["median_age"], weights),
                "median_personal_inc_weekly": weighted_mean(mdf["median_personal_inc_weekly"], weights),
                "median_household_inc_weekly": weighted_mean(mdf["median_household_inc_weekly"], weights),
                "census_median_rent_2021": weighted_mean(mdf["census_median_rent_2021"], weights),
                "median_mortgage_monthly": weighted_mean(mdf["median_mortgage_monthly"], weights),
                "avg_household_size": weighted_mean(mdf["avg_household_size"], weights),
                "share_age_20_34_pct": (float(mdf["pop_age_20_34"].sum()) / tot_pop * 100.0) if tot_pop > 0 else np.nan,
                "share_age_0_19_pct": (float(mdf["pop_age_0_19"].sum()) / tot_pop * 100.0) if tot_pop > 0 else np.nan,
                "share_age_65_plus_pct": (float(mdf["pop_age_65_plus"].sum()) / tot_pop * 100.0) if tot_pop > 0 else np.nan,
                "share_born_overseas_pct": (float(mdf["born_overseas"].sum()) / tot_pop * 100.0) if tot_pop > 0 else np.nan,
                "employment_to_pop_pct": (tot_emp / tot_15p * 100.0) if tot_15p > 0 else np.nan,
                "unemployment_rate_pct": (tot_unemp / tot_lf * 100.0) if tot_lf > 0 else np.nan,
                "labour_force_participation_pct": (tot_lf / tot_15p * 100.0) if tot_15p > 0 else np.nan,
                "bachelor_plus_share_pct": (float(mdf["bachelor_plus_total"].sum()) / tot_15p * 100.0) if tot_15p > 0 else np.nan,
                "mobility_1y_pct": (float(mdf["moved_diff_addr_1y"].sum()) / tot_mob * 100.0) if tot_mob > 0 else np.nan,
                "census_year": 2021,
            }
        )

    return pd.DataFrame(suburb_rows), pd.DataFrame(crosswalk_rows)


def main() -> None:
    """Execute the full data cleaning and integration pipeline."""
    ensure_directories()

    print("[build] Parsing Homes Victoria rental workbook ...")
    rental_history = parse_rental_workbook(RAW_DIR / "vic_rental_report.xlsx")
    rental_latest = build_rental_latest(rental_history)
    print(
        f"  -> {len(rental_history):,} history rows | "
        f"{rental_history['suburb_zone'].nunique()} metro zones | "
        f"latest period: {rental_latest['reference_period'].iloc[0]}"
    )

    print("[build] Loading ABS 2021 Census SAL tables and locality centroids ...")
    sal_df = load_abs_and_centroids()
    suburb_info, crosswalk = build_suburb_table(rental_history, sal_df)

    print("[build] Loading PTV stops and Victorian schools ...")
    stops = load_ptv_stops()
    schools = load_schools()
    print(f"  -> {len(stops):,} Greater Melbourne PTV stops | {len(schools):,} open schools")

    print("[build] Computing spatial proximity and catchment densities ...")
    suburb_info = compute_spatial_metrics(suburb_info, stops, schools)

    # Save tidy processed outputs
    rental_history.to_parquet(PROCESSED_DIR / "rental_history.parquet", index=False)
    rental_latest.to_parquet(PROCESSED_DIR / "rental_latest.parquet", index=False)
    suburb_info.to_parquet(PROCESSED_DIR / "suburb_info.parquet", index=False)
    stops.to_parquet(PROCESSED_DIR / "transport_stops.parquet", index=False)
    schools.to_parquet(PROCESSED_DIR / "schools.parquet", index=False)
    crosswalk.to_csv(PROCESSED_DIR / "suburb_crosswalk.csv", index=False)

    # Build transparent data quality & cleaning report
    unmatched_tokens = crosswalk[~crosswalk["matched"]][["suburb_zone", "raw_token"]].to_dict(orient="records")
    missing_summary = {
        col: int(cnt) for col, cnt in suburb_info.isna().sum().items() if cnt > 0
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_periods": {
            "rental_report": f"{rental_history['period_date'].min().strftime('%b %Y')} to {rental_latest['reference_period'].iloc[0]}",
            "rental_latest": rental_latest["reference_period"].iloc[0],
            "abs_census": "2021 Census (SAL)",
            "schools": "2025",
            "ptv_stops": "Latest DataVic / Transport Victoria snapshot",
        },
        "temporal_alignment_note": (
            "Rental medians reflect moving annual leases ending Jun 2026, while demographic "
            "and income indicators come from the 2021 ABS Census. Suburb-level rent-to-income "
            "ratios are therefore proxy indicators and not contemporaneous household budgets."
        ),
        "row_counts": {
            "rental_history": int(len(rental_history)),
            "rental_latest": int(len(rental_latest)),
            "suburb_zones": int(len(suburb_info)),
            "composite_zones": int(suburb_info["is_composite_zone"].sum()),
            "fully_matched_zones": int((suburb_info["n_matched_sals"] == suburb_info["n_expected_tokens"]).sum()),
            "zero_match_zones": int((suburb_info["n_matched_sals"] == 0).sum()),
            "ptv_stops_cleaned": int(len(stops)),
            "ptv_mode_counts": {k: int(v) for k, v in stops["mode"].value_counts().items()},
            "schools_open_metro": int(len(schools)),
        },
        "unmatched_crosswalk_tokens": unmatched_tokens,
        "suburb_missing_values": missing_summary,
    }
    report_path = PROCESSED_DIR / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[build] Done! Unmatched tokens: {len(unmatched_tokens)}")
    if unmatched_tokens:
        print("  -> Unmatched:", unmatched_tokens[:10])
    print(f"[build] Cleaning report saved to {report_path}")


if __name__ == "__main__":
    main()

"""Constraint-based, weighted suburb recommendation engine with explanations.

Design principles (matching the project blueprint):
1. Hard constraints (max weekly budget, max distance to target hub) are strictly
   separated from soft preferences (weights).
2. Missing component scores reduce confidence rather than being silently filled
   with optimistic values.
3. Every recommendation returns human-readable positive drivers, trade-offs,
   and a weight-sensitivity stability check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import PROFILE_WEIGHTS

PROPERTY_RENT_COLUMN = {
    "All properties": "rent_all_weekly",
    "1 bedroom flat": "rent_1br_flat_weekly",
    "2 bedroom flat": "rent_2br_flat_weekly",
    "3 bedroom flat": "rent_3br_flat_weekly",
    "2 bedroom house": "rent_2br_house_weekly",
    "3 bedroom house": "rent_3br_house_weekly",
    "4 bedroom house": "rent_4br_house_weekly",
}

PILLAR_LABELS = {
    "affordability": "Affordability",
    "transport": "Transport access",
    "lifestyle": "Urban amenities",
    "employment": "Local labour market",
}

PILLAR_SCORE_COL = {
    "affordability": "affordability_score",
    "transport": "transport_score",
    "lifestyle": "lifestyle_score",
    "employment": "employment_score",
}


@dataclass
class UserPreferences:
    """Validated user inputs for filtering and ranking suburbs."""

    max_weekly_rent: float = 650.0
    max_distance_cbd_km: float = 30.0
    max_distance_deakin_km: float | None = None
    property_type: str = "2 bedroom flat"
    profile: str = "Balanced"
    custom_weights: dict[str, float] | None = None
    transport_priority: str = "medium"  # low, medium, high
    regions: list[str] = field(default_factory=list)
    top_n: int = 10


def validate_and_resolve_weights(prefs: UserPreferences) -> dict[str, float]:
    """Validate user inputs and return normalised pillar weights summing to 1.0."""
    if prefs.max_weekly_rent <= 0:
        raise ValueError("max_weekly_rent must be positive.")
    if prefs.max_distance_cbd_km <= 0:
        raise ValueError("max_distance_cbd_km must be positive.")
    if prefs.max_distance_deakin_km is not None and prefs.max_distance_deakin_km <= 0:
        raise ValueError("max_distance_deakin_km must be positive when provided.")
    if prefs.property_type not in PROPERTY_RENT_COLUMN:
        raise ValueError(f"Unsupported property_type: {prefs.property_type}")
    if prefs.transport_priority not in {"low", "medium", "high"}:
        raise ValueError("transport_priority must be one of 'low', 'medium', or 'high'.")
    if prefs.top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if prefs.custom_weights is not None:
        raw = {k: float(prefs.custom_weights.get(k, 0.0)) for k in PILLAR_SCORE_COL}
        if any(v < 0 for v in raw.values()):
            raise ValueError("Weights cannot be negative.")
    elif prefs.profile in PROFILE_WEIGHTS:
        raw = dict(PROFILE_WEIGHTS[prefs.profile])
    else:
        raise ValueError(f"Unknown profile: {prefs.profile}")

    # Gently nudge transport weight when user sets explicit transport priority
    if prefs.custom_weights is None:
        if prefs.transport_priority == "high":
            raw["transport"] += 0.12
        elif prefs.transport_priority == "low":
            raw["transport"] = max(0.05, raw["transport"] - 0.10)

    total = sum(raw.values())
    if total <= 0:
        raise ValueError("At least one pillar weight must be greater than zero.")
    return {k: v / total for k, v in raw.items()}


def _build_explanation(row: pd.Series, weights: dict[str, float]) -> dict[str, Any]:
    """Generate transparent strengths, trade-offs, and missing-data warnings for a row."""
    available: list[tuple[str, float, float]] = []
    missing: list[str] = []

    for key, col in PILLAR_SCORE_COL.items():
        val = row.get(col)
        if pd.isna(val):
            missing.append(PILLAR_LABELS[key])
        else:
            available.append((PILLAR_LABELS[key], float(val), float(weights[key])))

    # Sort by score so explanations highlight genuine strengths vs compromises
    strengths = [f"{lbl} ({sc:.0f}/100)" for lbl, sc, _ in sorted(available, key=lambda x: x[1], reverse=True)[:2] if sc >= 55]
    tradeoffs = [f"{lbl} ({sc:.0f}/100)" for lbl, sc, _ in sorted(available, key=lambda x: x[1])[:2] if sc < 50]

    # Weighted contribution breakdown for chart/table display
    contributions = {
        key: (round(float(row[col]) * weights[key], 2) if pd.notna(row.get(col)) else np.nan)
        for key, col in PILLAR_SCORE_COL.items()
    }

    if not strengths and available:
        top_lbl, top_sc, _ = max(available, key=lambda x: x[1])
        strengths = [f"Best relative score: {top_lbl} ({top_sc:.0f}/100)"]

    confidence = "High" if not missing else ("Medium" if len(missing) == 1 else "Low")
    parts = [f"Matches budget at ${row['selected_rent_weekly']:.0f}/wk ({row['distance_cbd_km']:.1f} km from CBD)."]
    if strengths:
        parts.append("Strengths: " + ", ".join(strengths) + ".")
    if tradeoffs:
        parts.append("Trade-offs: " + ", ".join(tradeoffs) + ".")
    if missing:
        parts.append("Unavailable data: " + ", ".join(missing) + ".")

    return {
        "summary": " ".join(parts),
        "strengths": strengths,
        "tradeoffs": tradeoffs,
        "missing_pillars": missing,
        "confidence": confidence,
        "contributions": contributions,
    }


def _check_rank_stability(df: pd.DataFrame, weights: dict[str, float]) -> dict[str, Any]:
    """Perturb each weight by +/-10 percentage points and measure rank stability."""
    if len(df) < 3:
        return {"min_spearman_rho": None, "stability_label": "Insufficient candidates"}

    base_scores = df["recommendation_score"]
    rhos: list[float] = []

    for pillar in PILLAR_SCORE_COL:
        for delta in (-0.10, 0.10):
            perturbed = dict(weights)
            perturbed[pillar] = max(0.0, perturbed[pillar] + delta)
            total = sum(perturbed.values())
            if total <= 0:
                continue
            perturbed = {k: v / total for k, v in perturbed.items()}

            alt = np.zeros(len(df), dtype=float)
            w_den = np.zeros(len(df), dtype=float)
            for k, col in PILLAR_SCORE_COL.items():
                vals = df[col].to_numpy(dtype=float)
                ok = ~np.isnan(vals)
                alt += np.where(ok, vals * perturbed[k], 0.0)
                w_den += np.where(ok, perturbed[k], 0.0)
            alt_score = np.where(w_den > 0, alt / w_den, np.nan)
            rho, _ = spearmanr(base_scores, alt_score, nan_policy="omit")
            if not np.isnan(rho):
                rhos.append(float(rho))

    if not rhos:
        return {"min_spearman_rho": None, "stability_label": "N/A"}

    min_rho = min(rhos)
    if min_rho >= 0.90:
        label = "Robust (minimal shift under +/-10% weight changes)"
    elif min_rho >= 0.75:
        label = "Moderate sensitivity to weight changes"
    else:
        label = "High sensitivity — small preference changes reorder results"
    return {"min_spearman_rho": round(min_rho, 4), "stability_label": label}


def recommend_suburbs(
    features_df: pd.DataFrame,
    prefs: UserPreferences,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter suburbs by hard constraints, score them, and return explanations + diagnostics."""
    weights = validate_and_resolve_weights(prefs)
    rent_col = PROPERTY_RENT_COLUMN[prefs.property_type]

    df = features_df.copy()
    df["selected_rent_weekly"] = pd.to_numeric(df[rent_col], errors="coerce")
    total_zones = len(df)

    # Step 1: Hard constraints (strictly separated from soft preference weights)
    mask_rent_avail = df["selected_rent_weekly"].notna()
    mask_budget = mask_rent_avail & (df["selected_rent_weekly"] <= prefs.max_weekly_rent)
    mask_cbd = df["distance_cbd_km"].notna() & (df["distance_cbd_km"] <= prefs.max_distance_cbd_km)
    mask = mask_budget & mask_cbd

    if prefs.max_distance_deakin_km is not None:
        mask &= df["distance_deakin_burwood_km"].notna() & (
            df["distance_deakin_burwood_km"] <= prefs.max_distance_deakin_km
        )
    if prefs.regions:
        mask &= df["region"].isin(prefs.regions)

    filtered = df[mask].copy()

    diagnostics: dict[str, Any] = {
        "total_zones": int(total_zones),
        "zones_with_rent_data": int(mask_rent_avail.sum()),
        "zones_meeting_budget": int(mask_budget.sum()),
        "zones_meeting_all_constraints": int(len(filtered)),
        "resolved_weights": {k: round(v, 4) for k, v in weights.items()},
        "property_type": prefs.property_type,
        "rent_column_used": rent_col,
    }

    if filtered.empty:
        diagnostics["stability"] = {"min_spearman_rho": None, "stability_label": "No matching suburbs"}
        return filtered, diagnostics

    # Step 2: Weighted scoring across available pillars + explicit confidence penalty for missing data
    score_sum = np.zeros(len(filtered), dtype=float)
    w_used = np.zeros(len(filtered), dtype=float)
    for key, col in PILLAR_SCORE_COL.items():
        vals = pd.to_numeric(filtered[col], errors="coerce").to_numpy(dtype=float)
        ok = ~np.isnan(vals)
        score_sum += np.where(ok, vals * weights[key], 0.0)
        w_used += np.where(ok, weights[key], 0.0)

    filtered["data_weight_coverage"] = w_used
    raw_score = np.where(w_used > 0, score_sum / w_used, np.nan)
    # Slightly penalise missing components so incomplete data never jumps ahead unfairly
    filtered["recommendation_score"] = np.where(
        np.isnan(raw_score),
        np.nan,
        raw_score * (0.85 + 0.15 * np.clip(w_used, 0.0, 1.0)),
    )

    filtered = (
        filtered.dropna(subset=["recommendation_score"])
        .sort_values("recommendation_score", ascending=False)
        .reset_index(drop=True)
    )
    filtered["rank"] = np.arange(1, len(filtered) + 1)

    diagnostics["stability"] = _check_rank_stability(filtered, weights)

    top_df = filtered.head(prefs.top_n).copy()
    explanations = [_build_explanation(row, weights) for _, row in top_df.iterrows()]
    top_df["explanation"] = [e["summary"] for e in explanations]
    top_df["confidence"] = [e["confidence"] for e in explanations]
    top_df["missing_pillars"] = [", ".join(e["missing_pillars"]) if e["missing_pillars"] else "None" for e in explanations]
    for key in PILLAR_SCORE_COL:
        top_df[f"contrib_{key}"] = [e["contributions"][key] for e in explanations]

    return top_df, diagnostics

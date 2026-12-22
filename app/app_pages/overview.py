"""Overview page: dataset coverage, data freshness, headline metrics, and takeaways."""

import altair as alt
import pandas as pd
import streamlit as st

from app.data_loader import (
    load_cleaning_report,
    load_rental_history,
    load_rental_metrics,
    load_sensitivity_report,
    load_suburb_features,
)

features = load_suburb_features()
rental_hist = load_rental_history()
cleaning = load_cleaning_report()
rental_metrics = load_rental_metrics()
sensitivity = load_sensitivity_report()

st.markdown(
    "Explore which Greater Melbourne suburbs balance **housing affordability**, "
    "**public transport access**, **urban amenities**, and **local labour-market strength** "
    "for a given budget and lifestyle profile."
)

# Compute recent metro median rent sparkline (last 12 quarters)
metro_trend = (
    rental_hist[rental_hist["property_type"] == "All properties"]
    .groupby("period_date", as_index=False)["median_rent_weekly"]
    .median()
    .sort_values("period_date")
    .tail(16)
)
latest_med_rent = float(metro_trend["median_rent_weekly"].iloc[-1])
prev_year_med = float(metro_trend["median_rent_weekly"].iloc[-5])
yoy_delta = latest_med_rent - prev_year_med

best_model_name = rental_metrics["selected_model"]
best_mae = rental_metrics["models"][best_model_name]["oof_metrics"]["mae"]
matched_zones = cleaning["row_counts"]["fully_matched_zones"]
total_zones = cleaning["row_counts"]["suburb_zones"]

with st.container(horizontal=True):
    st.metric(
        "Metro zones covered",
        f"{matched_zones} / {total_zones}",
        f"{cleaning['row_counts']['composite_zones']} composite",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Metro median weekly rent",
        f"${latest_med_rent:.0f}/wk",
        f"${yoy_delta:+.0f} YoY",
        delta_color="inverse",
        border=True,
        chart_data=metro_trend["median_rent_weekly"].round(0).tolist(),
        chart_type="line",
    )
    st.metric(
        "PTV stops analysed",
        f"{cleaning['row_counts']['ptv_stops_cleaned']:,}",
        f"{cleaning['row_counts']['schools_open_metro']:,} open schools",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Best rental model MAE",
        f"${best_mae:.0f}/wk",
        f"{best_model_name}",
        delta_color="off",
        border=True,
    )

st.info(
    f"**Temporal alignment notice:** {cleaning['temporal_alignment_note']} "
    f"Rental snapshot: **{cleaning['reference_periods']['rental_latest']}** | "
    f"Census: **{cleaning['reference_periods']['abs_census']}**.",
    icon=":material/info:",
)

col_left, col_right = st.columns([1.25, 1])

with col_left:
    with st.container(border=True):
        st.subheader("Median weekly rent by region (all properties)")
        st.caption("Observed moving annual median rent ending Jun 2026 — Source: Homes Victoria / DFFH.")
        region_df = (
            features.dropna(subset=["rent_all_weekly"])
            .groupby("region", as_index=False)
            .agg(
                median_rent=("rent_all_weekly", "median"),
                suburbs=("zone_id", "count"),
                median_ratio=("affordability_ratio_pct", "median"),
            )
            .sort_values("median_rent", ascending=False)
        )
        chart = (
            alt.Chart(region_df)
            .mark_bar(cornerRadiusEnd=4, color="#1B365D")
            .encode(
                x=alt.X("median_rent:Q", title="Median weekly rent (AUD)"),
                y=alt.Y("region:N", sort="-x", title=None),
                tooltip=[
                    alt.Tooltip("region:N", title="Region"),
                    alt.Tooltip("median_rent:Q", title="Median rent ($/wk)", format=",.0f"),
                    alt.Tooltip("median_ratio:Q", title="Rent-to-income proxy (%)", format=".1f"),
                    alt.Tooltip("suburbs:Q", title="Suburb zones"),
                ],
            )
            .properties(height=310)
        )
        st.altair_chart(chart, width="stretch")

with col_right:
    with st.container(border=True):
        st.subheader("Why weights matter: sensitivity check")
        st.caption("Spearman rank correlation and top-10 overlap vs equal-weight baseline (25% each).")
        sens_rows = [
            {
                "Profile": name,
                "Spearman ρ": stats["spearman_rho_vs_baseline"],
                "Top-10 overlap": f"{stats['top10_overlap_count']}/10",
                "Avg rank shift": stats["mean_abs_rank_shift"],
            }
            for name, stats in sensitivity["profiles"].items()
        ]
        st.dataframe(
            pd.DataFrame(sens_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Spearman ρ": st.column_config.NumberColumn(format="%.3f"),
                "Avg rank shift": st.column_config.NumberColumn(format="%.1f places"),
            },
        )
        st.caption(
            "Changing priorities (e.g., Affordability-first) reshapes the top-10 list — "
            "reinforcing that no single 'best suburb' exists for everyone."
        )

st.subheader("Data coverage & research questions")
rq_cols = st.columns(3, border=True)
with rq_cols[0]:
    st.markdown("**RQ1–RQ2 · Market & drivers**")
    st.caption(
        "Which Melbourne suburbs are relatively affordable, and which observable features "
        "correlate most strongly with weekly rents? See *Explore suburbs* and *Rental intelligence*."
    )
with rq_cols[1]:
    st.markdown("**RQ3–RQ4 · Structure & prediction**")
    st.caption(
        "Can unsupervised clustering identify distinct urban archetypes, and how accurately "
        "can rent levels be predicted on unseen suburbs using `GroupKFold`? See *Suburb clusters* and *Model insights*."
    )
with rq_cols[2]:
    st.markdown("**RQ5 · Explainable decisions**")
    st.caption(
        "Given hard budget/commute constraints and lifestyle preferences, which suburbs rank highest "
        "and what are their trade-offs? See *Recommendations*."
    )

with st.expander("Data quality & unmatched zone audit"):
    st.json(
        {
            "reference_periods": cleaning["reference_periods"],
            "row_counts": cleaning["row_counts"],
            "unmatched_crosswalk_tokens": cleaning["unmatched_crosswalk_tokens"],
        }
    )

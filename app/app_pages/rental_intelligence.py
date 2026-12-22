"""Rental Intelligence page: historical trends, distributions, income vs rent, and predictions."""

import altair as alt
import pandas as pd
import streamlit as st

from app.data_loader import (
    load_oof_predictions,
    load_rental_history,
    load_rental_latest,
    load_suburb_features,
)

rental_hist = load_rental_history()
rental_latest = load_rental_latest()
features = load_suburb_features()
oof = load_oof_predictions()

st.caption(
    "Rental distributions and long-run quarterly trends (observed Homes Victoria data, Mar 2000 – Jun 2026) "
    "paired with out-of-fold model estimates (unseen-suburb GroupKFold validation)."
)

# Row 1: Historical trend explorer
with st.container(border=True):
    st.subheader("Quarterly rental trend (2000–2026)")
    c1, c2 = st.columns([1.2, 1.8])
    with c1:
        prop_types = sorted(rental_hist["property_type"].unique().tolist())
        sel_prop = st.selectbox(
            "Property type",
            prop_types,
            index=prop_types.index("2 bedroom flat") if "2 bedroom flat" in prop_types else 0,
            key="ri_prop",
        )
    with c2:
        regions = ["Greater Melbourne (Median)"] + sorted(rental_hist["region"].unique().tolist())
        sel_regions = st.multiselect(
            "Compare regions",
            regions,
            default=["Greater Melbourne (Median)", "Inner Melbourne", "Outer Western Melbourne"],
            key="ri_regions",
        )

    sub_hist = rental_hist[rental_hist["property_type"] == sel_prop].copy()
    series_parts = []
    if "Greater Melbourne (Median)" in sel_regions:
        g = sub_hist.groupby("period_date", as_index=False)["median_rent_weekly"].median()
        g["Series"] = "Greater Melbourne (Median)"
        series_parts.append(g)
    for reg in sel_regions:
        if reg == "Greater Melbourne (Median)":
            continue
        g = (
            sub_hist[sub_hist["region"] == reg]
            .groupby("period_date", as_index=False)["median_rent_weekly"]
            .median()
        )
        g["Series"] = reg
        series_parts.append(g)

    if series_parts:
        trend_df = pd.concat(series_parts, ignore_index=True)
        trend_chart = (
            alt.Chart(trend_df)
            .mark_line(strokeWidth=2.3)
            .encode(
                x=alt.X("period_date:T", title="Quarter"),
                y=alt.Y("median_rent_weekly:Q", title="Median weekly rent (AUD)"),
                color=alt.Color("Series:N", title="Area"),
                tooltip=[
                    alt.Tooltip("period_date:T", title="Period", format="%b %Y"),
                    alt.Tooltip("Series:N", title="Area"),
                    alt.Tooltip("median_rent_weekly:Q", title="Median rent ($/wk)", format="$%.0f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(trend_chart, width="stretch")

# Row 2: Distribution by property type + income vs rent scatter
col_a, col_b = st.columns(2)

with col_a:
    with st.container(border=True):
        st.subheader("Rent distribution by property type (Jun 2026)")
        st.caption("Observed suburb-level medians across Greater Melbourne.")
        dist_df = rental_latest[rental_latest["property_type"] != "All properties"].dropna(subset=["median_rent_weekly"])
        box = (
            alt.Chart(dist_df)
            .mark_boxplot(extent="min-max", size=34)
            .encode(
                x=alt.X("median_rent_weekly:Q", title="Median weekly rent (AUD)"),
                y=alt.Y(
                    "property_type:N",
                    sort=["1 bedroom flat", "2 bedroom flat", "3 bedroom flat", "2 bedroom house", "3 bedroom house", "4 bedroom house"],
                    title=None,
                ),
                color=alt.Color("property_type:N", legend=None),
            )
            .properties(height=300)
        )
        st.altair_chart(box, width="stretch")

with col_b:
    with st.container(border=True):
        st.subheader("Income vs rent (correlation, not causation)")
        st.caption("2021 ABS household income proxy vs Jun 2026 all-properties median rent.")
        sc_df = features.dropna(subset=["median_household_inc_weekly", "rent_all_weekly", "distance_cbd_km"])
        scatter = (
            alt.Chart(sc_df)
            .mark_circle(size=75, opacity=0.82)
            .encode(
                x=alt.X("median_household_inc_weekly:Q", title="Median weekly household income (2021 AUD)"),
                y=alt.Y("rent_all_weekly:Q", title="Median weekly rent (Jun 2026 AUD)"),
                color=alt.Color("distance_cbd_km:Q", title="CBD km", scale=alt.Scale(scheme="viridis", reverse=True)),
                tooltip=[
                    "suburb_zone",
                    "region",
                    alt.Tooltip("rent_all_weekly:Q", title="Rent ($/wk)", format="$%.0f"),
                    alt.Tooltip("median_household_inc_weekly:Q", title="Hhd income (2021)", format="$%.0f"),
                    alt.Tooltip("distance_cbd_km:Q", title="CBD km", format=".1f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(scatter, width="stretch")

# Row 3: Actual vs Out-of-Fold Predicted Rent Lookup
with st.container(border=True):
    st.subheader("Observed vs model-predicted weekly rent (unseen-suburb CV)")
    st.caption(
        "Predictions come from 5-fold GroupKFold out-of-fold validation — the model never saw the suburb "
        "during training for that fold. Large gaps indicate local factors missing from tabular features."
    )
    p1, p2 = st.columns([1.2, 1.8])
    with p1:
        sub_list = sorted(oof["suburb_zone"].unique().tolist())
        sel_sub = st.selectbox("Inspect suburb zone", sub_list, index=0, key="ri_oof_sub")
    sub_oof = oof[oof["suburb_zone"] == sel_sub][
        ["property_type", "median_rent_weekly", "predicted_rent_weekly", "residual", "abs_error", "lease_count"]
    ].sort_values("property_type")

    with p2:
        st.dataframe(
            sub_oof,
            hide_index=True,
            width="stretch",
            column_config={
                "property_type": "Property type",
                "median_rent_weekly": st.column_config.NumberColumn("Observed ($/wk)", format="$%.0f"),
                "predicted_rent_weekly": st.column_config.NumberColumn("Model pred ($/wk)", format="$%.0f"),
                "residual": st.column_config.NumberColumn("Diff (Obs - Pred)", format="$%+.0f"),
                "abs_error": st.column_config.NumberColumn("Abs error", format="$%.0f"),
                "lease_count": st.column_config.NumberColumn("Lease count", format="%d"),
            },
        )

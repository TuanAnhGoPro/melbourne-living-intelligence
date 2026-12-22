"""Recommendations page: constraint filtering, weighted ranking, explanations, and sensitivity."""

import altair as alt
import pandas as pd
import streamlit as st

from app.data_loader import load_suburb_features
from src.config import PROFILE_WEIGHTS
from src.recommendation.engine import PROPERTY_RENT_COLUMN, UserPreferences, recommend_suburbs

features = load_suburb_features()

st.caption(
    "Set **hard constraints** (maximum weekly budget and commute distance) separately from **soft lifestyle preferences**. "
    "Results are decision-support comparisons based on suburb-level medians — always verify current property listings."
)

col_form, col_results = st.columns([1, 2.1], gap="large")

with col_form:
    with st.container(border=True):
        st.subheader("Your preferences")
        prop_type = st.selectbox(
            "Property type",
            list(PROPERTY_RENT_COLUMN.keys()),
            index=2,  # 2 bedroom flat default
            key="rec_prop",
        )
        max_rent = st.slider("Max weekly rent (AUD)", 300, 1400, 650, step=25, key="rec_budget")
        max_cbd = st.slider("Max distance to Melbourne CBD (km)", 5, 55, 25, step=1, key="rec_cbd")

        use_deakin = st.checkbox("Also limit distance to Deakin Burwood", value=False, key="rec_use_deakin")
        max_deakin = (
            st.slider("Max distance to Deakin Burwood (km)", 3, 40, 15, step=1, key="rec_deakin")
            if use_deakin
            else None
        )

        profile = st.segmented_control(
            "Lifestyle profile",
            options=list(PROFILE_WEIGHTS.keys()),
            default="Balanced",
            key="rec_profile",
        )
        if not profile:
            profile = "Balanced"

        transport_priority = st.segmented_control(
            "Transport priority boost",
            options=["low", "medium", "high"],
            default="medium",
            format_func=str.capitalize,
            key="rec_transport",
        )
        if not transport_priority:
            transport_priority = "medium"

        use_custom = st.toggle("Use custom pillar weights", value=False, key="rec_custom_toggle")
        custom_weights = None
        if use_custom:
            w_aff = st.slider("Affordability weight", 0.0, 1.0, 0.30, 0.05, key="w_aff")
            w_trn = st.slider("Transport weight", 0.0, 1.0, 0.25, 0.05, key="w_trn")
            w_lif = st.slider("Amenities weight", 0.0, 1.0, 0.25, 0.05, key="w_lif")
            w_emp = st.slider("Employment weight", 0.0, 1.0, 0.20, 0.05, key="w_emp")
            if (w_aff + w_trn + w_lif + w_emp) > 0:
                custom_weights = {
                    "affordability": w_aff,
                    "transport": w_trn,
                    "lifestyle": w_lif,
                    "employment": w_emp,
                }

        top_n = st.slider("Number of recommendations", 5, 20, 10, key="rec_topn")

prefs = UserPreferences(
    max_weekly_rent=float(max_rent),
    max_distance_cbd_km=float(max_cbd),
    max_distance_deakin_km=float(max_deakin) if max_deakin is not None else None,
    property_type=prop_type,
    profile=profile,
    custom_weights=custom_weights,
    transport_priority=transport_priority,
    top_n=top_n,
)

recs, diag = recommend_suburbs(features, prefs)

with col_results:
    # Funnel + stability summary
    stab = diag["stability"]
    with st.container(horizontal=True):
        st.metric("Zones with rent data", f"{diag['zones_with_rent_data']} / {diag['total_zones']}", border=True)
        st.metric("Within budget", f"{diag['zones_meeting_budget']}", f"≤ ${max_rent}/wk", delta_color="off", border=True)
        st.metric("Matching all constraints", f"{diag['zones_meeting_all_constraints']}", border=True)
        rho_txt = f"{stab['min_spearman_rho']:.3f}" if stab["min_spearman_rho"] is not None else "N/A"
        st.metric("Weight stability (min ρ)", rho_txt, border=True)

    w_str = ", ".join(f"{k.capitalize()}: {v:.0%}" for k, v in diag["resolved_weights"].items())
    st.caption(f"**Resolved weights:** {w_str} · **Sensitivity check:** {stab['stability_label']}.")

    if recs.empty:
        st.warning(
            "No suburb zones satisfy all hard constraints. Try increasing your maximum weekly budget "
            "or maximum commute distance."
        )
        st.stop()

    with st.container(border=True):
        st.subheader(f"Top {len(recs)} recommended suburb zones")
        contrib_long = recs.melt(
            id_vars=["rank", "suburb_zone", "recommendation_score"],
            value_vars=["contrib_affordability", "contrib_transport", "contrib_lifestyle", "contrib_employment"],
            var_name="Component",
            value_name="Contribution",
        )
        comp_map = {
            "contrib_affordability": "Affordability",
            "contrib_transport": "Transport",
            "contrib_lifestyle": "Amenities",
            "contrib_employment": "Employment",
        }
        contrib_long["Component"] = contrib_long["Component"].map(comp_map)
        order = recs["suburb_zone"].tolist()

        stacked = (
            alt.Chart(contrib_long)
            .mark_bar(cornerRadiusEnd=2)
            .encode(
                x=alt.X("Contribution:Q", title="Weighted score contribution (max 100)"),
                y=alt.Y("suburb_zone:N", sort=order, title=None),
                color=alt.Color("Component:N", title="Pillar"),
                tooltip=[
                    "suburb_zone",
                    "Component",
                    alt.Tooltip("Contribution:Q", format=".1f"),
                    alt.Tooltip("recommendation_score:Q", title="Total score", format=".1f"),
                ],
            )
            .properties(height=max(240, len(recs) * 28))
        )
        st.altair_chart(stacked, width="stretch")

    st.subheader("Detailed explanations & trade-offs")
    for row in recs.itertuples(index=False):
        with st.container(border=True):
            h1, h2, h3 = st.columns([2.4, 1, 1])
            with h1:
                st.markdown(f"**#{row.rank} · {row.suburb_zone}** · :gray[{row.region}]")
            with h2:
                st.markdown(f"Score: **{row.recommendation_score:.1f}/100**")
            with h3:
                badge_color = "green" if row.confidence == "High" else ("orange" if row.confidence == "Medium" else "red")
                st.badge(f"{row.confidence} confidence", color=badge_color)
            st.caption(row.explanation)

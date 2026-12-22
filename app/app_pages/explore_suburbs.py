"""Explore Suburbs page: interactive spatial map and side-by-side comparison."""

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from app.data_loader import load_suburb_features

features = load_suburb_features()
mapped = features.dropna(subset=["centroid_lat", "centroid_lon"]).copy()

st.caption(
    "Interactive spatial view of Greater Melbourne rental zones. "
    "Observed data: Homes Victoria (Jun 2026) & ABS 2021 Census. Composite scores are project-defined indices (0–100)."
)

# Top filters in a clean horizontal bar
f1, f2, f3 = st.columns([1.2, 1.4, 1])
with f1:
    metric_options = {
        "Overall living score (0–100)": "overall_living_score",
        "Median weekly rent (AUD)": "rent_all_weekly",
        "Affordability score (0–100)": "affordability_score",
        "Transport access score (0–100)": "transport_score",
        "Urban amenities score (0–100)": "lifestyle_score",
        "Employment proxy score (0–100)": "employment_score",
    }
    selected_label = st.selectbox("Map colour metric", list(metric_options.keys()), key="explore_metric")
    metric_col = metric_options[selected_label]

with f2:
    all_regions = sorted(mapped["region"].dropna().unique().tolist())
    sel_regions = st.multiselect("Filter regions", all_regions, default=all_regions, key="explore_regions")

with f3:
    max_dist = st.slider("Max distance to CBD (km)", 5, 65, 50, key="explore_dist")

filtered = mapped[(mapped["region"].isin(sel_regions)) & (mapped["distance_cbd_km"] <= max_dist)].copy()

if filtered.empty:
    st.warning("No suburb zones match the selected filters.")
    st.stop()

# Map numeric value to intuitive colour ramp (low = warm slate/amber, high = deep teal/navy)
vals = pd.to_numeric(filtered[metric_col], errors="coerce")
v_min, v_max = float(vals.min()), float(vals.max())
denom = (v_max - v_min) if v_max > v_min else 1.0
norm = ((vals.fillna(v_min) - v_min) / denom).clip(0, 1)

if metric_col == "rent_all_weekly":
    # Higher rent shown in warmer terracotta, lower rent in cool teal
    filtered["r"] = (20 + 205 * norm).astype(int)
    filtered["g"] = (165 - 110 * norm).astype(int)
    filtered["b"] = (155 - 115 * norm).astype(int)
else:
    # Higher score shown in deeper navy-teal
    filtered["r"] = (225 - 195 * norm).astype(int)
    filtered["g"] = (180 - 45 * norm).astype(int)
    filtered["b"] = (100 + 60 * norm).astype(int)

filtered["radius"] = 650 + 1150 * norm
filtered["rent_fmt"] = filtered["rent_all_weekly"].map(lambda x: f"${x:,.0f}/wk" if pd.notna(x) else "N/A")
filtered["metric_fmt"] = vals.map(lambda x: f"{x:,.1f}" if pd.notna(x) else "N/A")

with st.container(border=True):
    st.subheader(f"Spatial distribution: {selected_label}")
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=filtered,
        get_position="[centroid_lon, centroid_lat]",
        get_fill_color="[r, g, b, 205]",
        get_line_color="[255, 255, 255, 180]",
        stroked=True,
        line_width_min_pixels=1,
        get_radius="radius",
        pickable=True,
    )
    view = pdk.ViewState(
        latitude=float(filtered["centroid_lat"].mean()),
        longitude=float(filtered["centroid_lon"].mean()),
        zoom=9.6,
        pitch=0,
    )
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={
            "html": (
                "<b>{suburb_zone}</b> ({region})<br/>"
                "Median rent: {rent_fmt}<br/>"
                f"{selected_label}: {{metric_fmt}}<br/>"
                "CBD distance: {distance_cbd_km:.1f} km"
            ),
            "style": {"backgroundColor": "#0F172A", "color": "#F8FAFC", "fontSize": "12px"},
        },
    )
    st.pydeck_chart(deck, width="stretch", height=440)

# Side-by-side comparison section
st.subheader("Compare suburbs side by side")
suburb_choices = sorted(mapped["suburb_zone"].unique().tolist())
default_sel = [s for s in st.session_state.selected_compare_suburbs if s in suburb_choices]
selected_suburbs = st.multiselect(
    "Pick up to 5 suburbs to compare",
    suburb_choices,
    default=default_sel,
    max_selections=5,
    key="compare_picker",
)
st.session_state.selected_compare_suburbs = selected_suburbs

if selected_suburbs:
    comp = mapped[mapped["suburb_zone"].isin(selected_suburbs)].copy()
    c1, c2 = st.columns([1.1, 1])

    with c1:
        with st.container(border=True):
            st.markdown("**Sub-index comparison (0–100, higher is better)**")
            long_comp = comp.melt(
                id_vars=["suburb_zone"],
                value_vars=["affordability_score", "transport_score", "lifestyle_score", "employment_score"],
                var_name="Pillar",
                value_name="Score",
            )
            pillar_map = {
                "affordability_score": "Affordability",
                "transport_score": "Transport",
                "lifestyle_score": "Amenities",
                "employment_score": "Employment",
            }
            long_comp["Pillar"] = long_comp["Pillar"].map(pillar_map)
            bar = (
                alt.Chart(long_comp)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Index score (0–100)"),
                    y=alt.Y("Pillar:N", title=None),
                    yOffset="suburb_zone:N",
                    color=alt.Color("suburb_zone:N", title="Suburb zone"),
                    tooltip=["suburb_zone", "Pillar", alt.Tooltip("Score:Q", format=".1f")],
                )
                .properties(height=270)
            )
            st.altair_chart(bar, width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown("**Key indicators (same reference periods)**")
            disp_cols = [
                "suburb_zone",
                "region",
                "rent_all_weekly",
                "affordability_ratio_pct",
                "distance_cbd_km",
                "distance_deakin_burwood_km",
                "nearest_train_km",
                "median_household_inc_weekly",
            ]
            st.dataframe(
                comp[disp_cols],
                hide_index=True,
                width="stretch",
                column_config={
                    "suburb_zone": "Suburb",
                    "region": "Region",
                    "rent_all_weekly": st.column_config.NumberColumn("Rent ($/wk)", format="$%.0f"),
                    "affordability_ratio_pct": st.column_config.NumberColumn("Rent/Inc proxy", format="%.1f%%"),
                    "distance_cbd_km": st.column_config.NumberColumn("CBD km", format="%.1f"),
                    "distance_deakin_burwood_km": st.column_config.NumberColumn("Deakin km", format="%.1f"),
                    "nearest_train_km": st.column_config.NumberColumn("Nearest train km", format="%.2f"),
                    "median_household_inc_weekly": st.column_config.NumberColumn("Hhd inc (2021)", format="$%.0f"),
                },
            )

with st.expander("Full suburb dataset table"):
    table_cols = [
        "suburb_zone",
        "region",
        "postcode",
        "rent_all_weekly",
        "affordability_ratio_pct",
        "distance_cbd_km",
        "overall_living_score",
        "affordability_score",
        "transport_score",
        "lifestyle_score",
        "employment_score",
        "is_composite_zone",
    ]
    st.dataframe(
        filtered[table_cols].sort_values(metric_col, ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "rent_all_weekly": st.column_config.NumberColumn("Rent ($/wk)", format="$%.0f"),
            "affordability_ratio_pct": st.column_config.NumberColumn("Rent/Inc (%)", format="%.1f"),
            "distance_cbd_km": st.column_config.NumberColumn("CBD km", format="%.1f"),
            "overall_living_score": st.column_config.ProgressColumn("Overall", min_value=0, max_value=100, format="%.0f"),
        },
    )

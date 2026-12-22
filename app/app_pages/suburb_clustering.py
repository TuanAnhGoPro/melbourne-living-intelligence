"""Suburb Clustering page: silhouette sweep, PCA projection, cluster profiles, and member lookup."""

import altair as alt
import pandas as pd
import streamlit as st

from app.data_loader import load_cluster_profiles, load_clustering_metrics, load_suburb_clusters

clusters = load_suburb_clusters()
profiles = load_cluster_profiles()
metrics = load_clustering_metrics()

st.caption(
    "Unsupervised segmentation of Greater Melbourne suburb zones based on affordability, rent, "
    "CBD distance, density, transport, amenities, and ABS 2021 socioeconomic indicators. "
    "Labels are assigned after inspecting each cluster's median feature profile."
)

# Top KPI row
with st.container(horizontal=True):
    st.metric("Suburb zones clustered", f"{metrics['n_suburbs_clustered']}", border=True)
    st.metric("Selected clusters (k)", f"{metrics['selected_k']}", "K-Means", delta_color="off", border=True)
    sel_row = next(r for r in metrics["k_sweep"] if r["k"] == metrics["selected_k"])
    st.metric("Silhouette score", f"{sel_row['silhouette']:.3f}", f"Ward: {metrics['comparison_hierarchical_ward']['silhouette']:.3f}", delta_color="off", border=True)
    st.metric("Bootstrap ARI stability", f"{sel_row['bootstrap_ari']:.3f}", f"K-Means vs Ward ARI: {metrics['comparison_hierarchical_ward']['ari_vs_kmeans']:.3f}", delta_color="off", border=True)

col_pca, col_k = st.columns([1.4, 1])

with col_pca:
    with st.container(border=True):
        ev1, ev2 = metrics["pca_explained_variance_ratio"]
        st.subheader("2D PCA visualisation of suburb clusters")
        st.caption(
            f"PC1 ({ev1:.1%}) and PC2 ({ev2:.1%}) capture {metrics['pca_cumulative_variance']:.1%} "
            "of total variance. PCA is used for visualisation only — not as proof that clusters are true categories."
        )
        pca_chart = (
            alt.Chart(clusters)
            .mark_circle(size=95, opacity=0.88, stroke="#FFFFFF", strokeWidth=0.8)
            .encode(
                x=alt.X("pc1:Q", title=f"PC1 ({ev1:.1%} variance)"),
                y=alt.Y("pc2:Q", title=f"PC2 ({ev2:.1%} variance)"),
                color=alt.Color("cluster_label:N", title="Cluster archetype"),
                tooltip=[
                    "suburb_zone",
                    "region",
                    "cluster_label",
                    alt.Tooltip("rent_all_weekly:Q", title="Rent ($/wk)", format="$%.0f"),
                    alt.Tooltip("distance_cbd_km:Q", title="CBD km", format=".1f"),
                    alt.Tooltip("transport_score:Q", title="Transport", format=".1f"),
                    alt.Tooltip("affordability_ratio_pct:Q", title="Rent/Inc proxy", format=".1f"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(pca_chart, width="stretch")

with col_k:
    with st.container(border=True):
        st.subheader("Cluster selection diagnostics (k = 2–8)")
        st.caption("Balancing silhouette separation with resampling stability (bootstrap ARI).")
        sweep_df = pd.DataFrame(metrics["k_sweep"])
        sweep_long = sweep_df.melt(
            id_vars=["k"],
            value_vars=["silhouette", "bootstrap_ari"],
            var_name="Metric",
            value_name="Value",
        )
        sweep_long["Metric"] = sweep_long["Metric"].map(
            {"silhouette": "Silhouette score", "bootstrap_ari": "Bootstrap ARI stability"}
        )
        k_chart = (
            alt.Chart(sweep_long)
            .mark_line(point=True, strokeWidth=2.2)
            .encode(
                x=alt.X("k:O", title="Number of clusters (k)"),
                y=alt.Y("Value:Q", title="Score"),
                color=alt.Color("Metric:N", title=None),
                tooltip=["k", "Metric", alt.Tooltip("Value:Q", format=".3f")],
            )
            .properties(height=280)
        )
        st.altair_chart(k_chart, width="stretch")
        st.caption(metrics["selection_rationale"])

with st.container(border=True):
    st.subheader("Cluster median profiles")
    st.dataframe(
        profiles,
        hide_index=True,
        width="stretch",
        column_config={
            "cluster_id": "ID",
            "cluster_label": "Cluster archetype",
            "suburb_count": "Zones",
            "median_rent_weekly": st.column_config.NumberColumn("Rent ($/wk)", format="$%.0f"),
            "median_affordability_ratio_pct": st.column_config.NumberColumn("Rent/Inc proxy", format="%.1f%%"),
            "median_distance_cbd_km": st.column_config.NumberColumn("CBD km", format="%.1f"),
            "median_transport_score": st.column_config.NumberColumn("Transport", format="%.1f"),
            "median_lifestyle_score": st.column_config.NumberColumn("Amenities", format="%.1f"),
            "median_employment_score": st.column_config.NumberColumn("Employment", format="%.1f"),
            "median_household_inc_weekly": st.column_config.NumberColumn("Hhd inc (2021)", format="$%.0f"),
            "median_age": st.column_config.NumberColumn("Med. age", format="%.1f"),
            "median_bachelor_plus_pct": st.column_config.NumberColumn("Uni degree (%)", format="%.1f%%"),
        },
    )

with st.expander("Browse suburbs in each cluster"):
    sel_cluster = st.selectbox(
        "Filter by cluster archetype",
        sorted(clusters["cluster_label"].unique().tolist()),
        key="cluster_browse",
    )
    sub_c = clusters[clusters["cluster_label"] == sel_cluster][
        ["suburb_zone", "region", "rent_all_weekly", "affordability_ratio_pct", "distance_cbd_km", "transport_score", "overall_living_score"]
    ].sort_values("overall_living_score", ascending=False)
    st.dataframe(sub_c, hide_index=True, width="stretch")

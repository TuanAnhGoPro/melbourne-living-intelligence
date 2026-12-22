"""Model Insights page: CV benchmark, residual diagnostics, permutation importance, SHAP, and limitations."""

import altair as alt
import pandas as pd
import streamlit as st

from app.data_loader import (
    load_error_tables,
    load_oof_predictions,
    load_permutation_importance,
    load_rental_metrics,
    load_shap_summary,
)

metrics = load_rental_metrics()
oof = load_oof_predictions()
perm_df = load_permutation_importance()
shap_df = load_shap_summary()
err_prop, err_reg = load_error_tables()

best_name = metrics["selected_model"]
best_m = metrics["models"][best_name]["oof_metrics"]
base_m = metrics["models"][metrics["baseline_model"]]["oof_metrics"]

st.caption(
    f"Evaluation scheme: **{metrics['validation_scheme']}** across **{metrics['n_rows']}** "
    f"suburb × property-type rows (**{metrics['n_suburb_zones']}** unique suburb zones, {metrics['reference_period']})."
)

# Model comparison KPI row
with st.container(horizontal=True):
    st.metric("Selected model", best_name, border=True)
    st.metric(
        "Out-of-fold MAE",
        f"${best_m['mae']:.2f}/wk",
        f"-${base_m['mae'] - best_m['mae']:.2f} vs baseline",
        delta_color="normal",
        border=True,
    )
    st.metric("Out-of-fold RMSE", f"${best_m['rmse']:.2f}/wk", f"Baseline: ${base_m['rmse']:.2f}", delta_color="off", border=True)
    st.metric("Out-of-fold R²", f"{best_m['r2']:.3f}", f"MAPE: {best_m['mape_pct']:.1f}%", delta_color="off", border=True)

# Benchmark table
with st.container(border=True):
    st.subheader("Cross-validation model benchmark")
    rows = []
    for name, info in metrics["models"].items():
        m = info["oof_metrics"]
        sd = info["cv_fold_std"]
        rows.append(
            {
                "Model": name,
                "MAE ($/wk)": m["mae"],
                "MAE Fold SD": sd["mae"],
                "RMSE ($/wk)": m["rmse"],
                "R²": m["r2"],
                "R² Fold SD": sd["r2"],
                "MAPE (%)": m["mape_pct"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows).sort_values("MAE ($/wk)"),
        hide_index=True,
        width="stretch",
        column_config={
            "MAE ($/wk)": st.column_config.NumberColumn(format="$%.2f"),
            "MAE Fold SD": st.column_config.NumberColumn(format="±$%.2f"),
            "RMSE ($/wk)": st.column_config.NumberColumn(format="$%.2f"),
            "R²": st.column_config.NumberColumn(format="%.4f"),
            "R² Fold SD": st.column_config.NumberColumn(format="±%.4f"),
            "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

# Residual diagnostics
col_l, col_r = st.columns(2)
with col_l:
    with st.container(border=True):
        st.subheader("Predicted vs observed rent (unseen suburbs)")
        max_v = float(max(oof["median_rent_weekly"].max(), oof["predicted_rent_weekly"].max())) * 1.05
        line_df = pd.DataFrame({"x": [0, max_v], "y": [0, max_v]})
        diag_line = alt.Chart(line_df).mark_line(strokeDash=[5, 4], color="#64748B").encode(x="x:Q", y="y:Q")
        pts = (
            alt.Chart(oof)
            .mark_circle(size=45, opacity=0.65)
            .encode(
                x=alt.X("median_rent_weekly:Q", title="Observed median rent ($/wk)"),
                y=alt.Y("predicted_rent_weekly:Q", title="Predicted median rent ($/wk)"),
                color=alt.Color("property_type:N", title="Property type"),
                tooltip=[
                    "suburb_zone",
                    "property_type",
                    alt.Tooltip("median_rent_weekly:Q", title="Observed", format="$%.0f"),
                    alt.Tooltip("predicted_rent_weekly:Q", title="Predicted", format="$%.0f"),
                    alt.Tooltip("residual:Q", title="Residual", format="$%+.0f"),
                ],
            )
        )
        st.altair_chart((diag_line + pts).properties(height=310), width="stretch")

with col_r:
    with st.container(border=True):
        st.subheader("Residual distribution (Observed − Predicted)")
        res_hist = (
            alt.Chart(oof)
            .mark_bar(color="#1B365D", opacity=0.85)
            .encode(
                x=alt.X("residual:Q", bin=alt.Bin(maxbins=35), title="Residual ($/week)"),
                y=alt.Y("count():Q", title="Number of observations"),
                tooltip=["count()"],
            )
            .properties(height=310)
        )
        zero_rule = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color="#DC2626", strokeWidth=2).encode(x="z:Q")
        st.altair_chart(res_hist + zero_rule, width="stretch")

# Explainability row
exp_l, exp_r = st.columns(2)
with exp_l:
    with st.container(border=True):
        st.subheader("Permutation importance (out-of-fold)")
        st.caption("Mean increase in MAE ($/wk) when each feature is shuffled on unseen suburbs.")
        top_perm = perm_df.head(12)
        p_chart = (
            alt.Chart(top_perm)
            .mark_bar(cornerRadiusEnd=3, color="#0F766E")
            .encode(
                x=alt.X("mae_increase_when_shuffled:Q", title="MAE increase ($/wk)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("mae_increase_when_shuffled:Q", format="+.2f"), alt.Tooltip("std:Q", format="±%.2f")],
            )
            .properties(height=310)
        )
        st.altair_chart(p_chart, width="stretch")

with exp_r:
    with st.container(border=True):
        st.subheader("Global SHAP feature contribution")
        if shap_df is not None:
            st.caption("Mean |SHAP| magnitude in weekly AUD (note: correlated features share attribution).")
            top_shap = shap_df.head(12)
            s_chart = (
                alt.Chart(top_shap)
                .mark_bar(cornerRadiusEnd=3, color="#1D4ED8")
                .encode(
                    x=alt.X("mean_abs_shap:Q", title="Mean |SHAP value| ($/wk)"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=["feature", alt.Tooltip("mean_abs_shap:Q", format=".2f")],
                )
                .properties(height=310)
            )
            st.altair_chart(s_chart, width="stretch")
        else:
            st.info("SHAP summary file not generated.")

# Error breakdown tables
err_l, err_r = st.columns(2)
with err_l:
    with st.container(border=True):
        st.markdown("**Error breakdown by property type**")
        st.dataframe(
            err_prop,
            hide_index=True,
            width="stretch",
            column_config={
                "mae": st.column_config.NumberColumn("MAE", format="$%.1f"),
                "mean_residual": st.column_config.NumberColumn("Bias (Obs−Pred)", format="$%+.1f"),
                "median_rent": st.column_config.NumberColumn("Median rent", format="$%.0f"),
            },
        )
with err_r:
    with st.container(border=True):
        st.markdown("**Error breakdown by region**")
        st.dataframe(
            err_reg,
            hide_index=True,
            width="stretch",
            column_config={
                "mae": st.column_config.NumberColumn("MAE", format="$%.1f"),
                "mean_residual": st.column_config.NumberColumn("Bias (Obs−Pred)", format="$%+.1f"),
            },
        )

# Leakage controls & ethical limitations
with st.container(border=True):
    st.subheader("Data leakage controls & known limitations")
    st.markdown(
        "- **Excluded leaky features:** `" + "`, `".join(metrics["excluded_leaky_features"]) + "`.\n"
        "- **Median ≠ listing price:** Suburb medians summarise executed bonds and hide dwelling quality, renovation, and street-level variance.\n"
        "- **Temporal mismatch:** ABS income/demographic covariates are from **2021**, whereas rentals reflect leases ending **Jun 2026**.\n"
        "- **Non-causal importance:** Permutation importance and SHAP describe predictive associations, not causal effects of adding a school or station.\n"
        "- **Service quality gap:** Stop counts and proximity do not capture timetable frequency, crowding, or actual door-to-door commute time."
    )

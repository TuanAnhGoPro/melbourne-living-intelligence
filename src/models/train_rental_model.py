"""Train and evaluate suburb-level rental price prediction models.

Validation strategy:
- GroupKFold(n_splits=5) grouped by `zone_id` so the same suburb never appears
  in both train and validation folds across different property types.
- All imputers, scalers, and encoders live inside sklearn Pipelines to prevent
  preprocessing leakage.
- Direct rent-proxy columns (census 2021 rent, historical lags, affordability
  ratio) are deliberately excluded from model features.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ensure_directories
from src.evaluation.reporting import regression_metrics

TARGET_COL = "median_rent_weekly"
GROUP_COL = "zone_id"
CAT_FEATURES = ["property_type"]

# Observable non-leaky features representing geography, transit, amenities, and demographics
NUM_FEATURES = [
    "distance_cbd_km",
    "distance_deakin_burwood_km",
    "log_pop_density",
    "median_age",
    "median_household_inc_weekly",
    "median_personal_inc_weekly",
    "avg_household_size",
    "share_age_20_34_pct",
    "share_age_65_plus_pct",
    "share_born_overseas_pct",
    "employment_to_pop_pct",
    "unemployment_rate_pct",
    "bachelor_plus_share_pct",
    "mobility_1y_pct",
    "nearest_train_km",
    "train_density_3km",
    "nearest_tram_km",
    "tram_density_2km",
    "nearest_bus_km",
    "bus_density_1_5km",
    "nearest_school_km",
    "schools_per_sqkm_3km",
]

ALL_FEATURES = CAT_FEATURES + NUM_FEATURES


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build a leakage-safe preprocessing transformer for numeric and categorical features."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ]
    )


def get_candidate_models() -> dict[str, Pipeline]:
    """Define baseline, linear, bagging, and boosting candidates."""
    return {
        "Dummy (Median Baseline)": Pipeline(
            [("prep", build_preprocessor(scale_numeric=False)), ("model", DummyRegressor(strategy="median"))]
        ),
        "Ridge Regression": Pipeline(
            [("prep", build_preprocessor(scale_numeric=True)), ("model", Ridge(alpha=10.0))]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_depth=5,
                        min_samples_leaf=10,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def compute_shap_summary(best_pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Compute mean absolute SHAP contribution per transformed feature (best-effort)."""
    prep = best_pipeline.named_steps["prep"]
    model = best_pipeline.named_steps["model"]
    X_trans = prep.transform(X)
    raw_names = prep.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    X_df = pd.DataFrame(X_trans, columns=clean_names)

    # Use TreeExplainer for tree-based estimators, generic Explainer otherwise
    if isinstance(model, (RandomForestRegressor, HistGradientBoostingRegressor)):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_df)
    else:
        bg = shap.sample(X_df, min(100, len(X_df)), random_state=RANDOM_STATE)
        explainer = shap.Explainer(model.predict, bg)
        shap_vals = explainer(X_df).values

    mean_abs = np.abs(shap_vals).mean(axis=0)
    mean_signed = shap_vals.mean(axis=0)
    summary = (
        pd.DataFrame(
            {
                "feature": clean_names,
                "mean_abs_shap": mean_abs,
                "mean_shap": mean_signed,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def main() -> None:
    """Run GroupKFold CV, residual diagnostics, permutation importance, and SHAP."""
    ensure_directories()
    df = pd.read_parquet(PROCESSED_DIR / "rental_model_table.parquet")
    df = df.dropna(subset=[TARGET_COL, GROUP_COL]).reset_index(drop=True)

    # Drop zones lacking ABS match completely (e.g., rural LGA-level zone) so models train on complete geogs
    df = df.dropna(subset=["distance_cbd_km"]).reset_index(drop=True)

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].to_numpy(dtype=float)
    groups = df[GROUP_COL].to_numpy()

    gkf = GroupKFold(n_splits=5)
    candidates = get_candidate_models()

    model_results: dict[str, Any] = {}
    oof_predictions: dict[str, np.ndarray] = {}

    print(f"[rental_ml] Evaluating {len(candidates)} models on {len(df)} rows across {df[GROUP_COL].nunique()} suburb zones (5-fold GroupKFold) ...")

    for name, pipeline in candidates.items():
        oof_pred = np.zeros(len(df), dtype=float)
        fold_metrics: list[dict[str, float]] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
            pipeline.fit(X.iloc[tr_idx], y[tr_idx])
            preds = pipeline.predict(X.iloc[va_idx])
            oof_pred[va_idx] = preds
            fold_metrics.append(regression_metrics(y[va_idx], preds))

        oof_m = regression_metrics(y, oof_pred)
        mae_std = float(np.std([m["mae"] for m in fold_metrics]))
        rmse_std = float(np.std([m["rmse"] for m in fold_metrics]))
        r2_std = float(np.std([m["r2"] for m in fold_metrics]))

        model_results[name] = {
            "oof_metrics": oof_m,
            "cv_fold_std": {
                "mae": round(mae_std, 2),
                "rmse": round(rmse_std, 2),
                "r2": round(r2_std, 4),
            },
            "fold_metrics": fold_metrics,
        }
        oof_predictions[name] = oof_pred
        print(
            f"  - {name:25s}: MAE=${oof_m['mae']:.2f}/wk (±{mae_std:.2f}) | "
            f"RMSE=${oof_m['rmse']:.2f} | R2={oof_m['r2']:.4f}"
        )

    # Select best non-baseline model by lowest out-of-fold MAE
    non_baseline = {k: v for k, v in model_results.items() if "Dummy" not in k}
    best_name = min(non_baseline, key=lambda k: non_baseline[k]["oof_metrics"]["mae"])
    print(f"[rental_ml] Selected best model: {best_name}")

    # Persist out-of-fold predictions & residuals for error analysis
    best_oof = oof_predictions[best_name]
    oof_df = df[
        [
            "zone_id",
            "suburb_zone",
            "region",
            "property_type",
            "reference_period",
            "lease_count",
            "distance_cbd_km",
            TARGET_COL,
        ]
    ].copy()
    oof_df["predicted_rent_weekly"] = np.round(best_oof, 2)
    oof_df["residual"] = np.round(oof_df[TARGET_COL] - oof_df["predicted_rent_weekly"], 2)
    oof_df["abs_error"] = oof_df["residual"].abs()
    oof_df["pct_error"] = np.where(
        oof_df[TARGET_COL] > 0, oof_df["residual"] / oof_df[TARGET_COL] * 100.0, np.nan
    )
    oof_df["model_name"] = best_name
    oof_df.to_parquet(REPORTS_DIR / "rental_oof_predictions.parquet", index=False)

    # Error breakdown by property type and region
    by_prop = (
        oof_df.groupby("property_type", as_index=False)
        .agg(n=(TARGET_COL, "count"), mae=("abs_error", "mean"), mean_residual=("residual", "mean"), median_rent=(TARGET_COL, "median"))
        .sort_values("mae", ascending=False)
    )
    by_region = (
        oof_df.groupby("region", as_index=False)
        .agg(n=(TARGET_COL, "count"), mae=("abs_error", "mean"), mean_residual=("residual", "mean"))
        .sort_values("mae", ascending=False)
    )
    by_prop.to_csv(REPORTS_DIR / "error_by_property_type.csv", index=False)
    by_region.to_csv(REPORTS_DIR / "error_by_region.csv", index=False)

    # Compute out-of-fold permutation importance on the last GroupKFold split (unseen suburbs)
    best_pipe_eval = get_candidate_models()[best_name]
    splits = list(gkf.split(X, y, groups))
    perm_scores = np.zeros(len(ALL_FEATURES), dtype=float)
    perm_stds = np.zeros(len(ALL_FEATURES), dtype=float)
    for tr_idx, va_idx in splits:
        best_pipe_eval.fit(X.iloc[tr_idx], y[tr_idx])
        perm = permutation_importance(
            best_pipe_eval,
            X.iloc[va_idx],
            y[va_idx],
            scoring="neg_mean_absolute_error",
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        perm_scores += perm.importances_mean / len(splits)
        perm_stds += perm.importances_std / len(splits)

    perm_df = (
        pd.DataFrame(
            {
                "feature": ALL_FEATURES,
                "mae_increase_when_shuffled": np.round(perm_scores, 3),
                "std": np.round(perm_stds, 3),
            }
        )
        .sort_values("mae_increase_when_shuffled", ascending=False)
        .reset_index(drop=True)
    )
    perm_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)

    # Refit best pipeline on full dataset for deployment and SHAP global summary
    final_pipeline = get_candidate_models()[best_name]
    final_pipeline.fit(X, y)
    joblib.dump(
        {
            "pipeline": final_pipeline,
            "model_name": best_name,
            "features": ALL_FEATURES,
            "cat_features": CAT_FEATURES,
            "num_features": NUM_FEATURES,
            "target": TARGET_COL,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "reference_period": str(df["reference_period"].iloc[0]),
        },
        MODELS_DIR / "rental_price_pipeline.joblib",
    )

    try:
        shap_df = compute_shap_summary(final_pipeline, X)
        shap_df.to_csv(REPORTS_DIR / "shap_summary.csv", index=False)
        print(f"[rental_ml] Saved SHAP global summary ({len(shap_df)} features)")
    except Exception as exc:
        print(f"[rental_ml] Warning: SHAP summary skipped ({exc})")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_period": str(df["reference_period"].iloc[0]),
        "n_rows": int(len(df)),
        "n_suburb_zones": int(df[GROUP_COL].nunique()),
        "validation_scheme": "5-fold GroupKFold grouped by zone_id (prevents cross-property suburb leakage)",
        "features_used": ALL_FEATURES,
        "excluded_leaky_features": [
            "rent_1y_ago",
            "rent_5y_ago",
            "census_median_rent_2021",
            "affordability_ratio_pct",
            "affordability_score",
            "overall_living_score",
        ],
        "selected_model": best_name,
        "baseline_model": "Dummy (Median Baseline)",
        "models": model_results,
    }
    (REPORTS_DIR / "rental_model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[rental_ml] Metrics & artifacts saved under {REPORTS_DIR}")


if __name__ == "__main__":
    main()

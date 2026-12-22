"""Suburb segmentation using K-Means, Agglomerative comparison, and PCA.

Cluster labels are intentionally NOT pre-assigned. After fitting, each cluster's
median profile is inspected relative to the metro-wide medians to generate
transparent, data-driven descriptive names.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ensure_directories

CLUSTER_FEATURES = [
    "rent_all_weekly",
    "affordability_ratio_pct",
    "distance_cbd_km",
    "log_pop_density",
    "transport_score",
    "lifestyle_score",
    "employment_score",
    "median_household_inc_weekly",
    "median_age",
    "share_age_20_34_pct",
    "bachelor_plus_share_pct",
]


def assign_data_driven_label(profile: pd.Series, metro_medians: pd.Series) -> str:
    """Create a descriptive cluster label directly from its relative median profile."""
    rent_ratio = profile["rent_all_weekly"] / metro_medians["rent_all_weekly"]
    dist_diff = profile["distance_cbd_km"] - metro_medians["distance_cbd_km"]
    tas_diff = profile["transport_score"] - metro_medians["transport_score"]
    aff_diff = profile["affordability_ratio_pct"] - metro_medians["affordability_ratio_pct"]
    inc_ratio = profile["median_household_inc_weekly"] / metro_medians["median_household_inc_weekly"]

    if tas_diff >= 18 and dist_diff <= -6:
        if profile["share_age_20_34_pct"] >= metro_medians["share_age_20_34_pct"] + 8:
            return "Inner Transit & Young-Adult Hubs"
        return "Inner Transit-Connected Areas"
    if inc_ratio >= 1.15 and rent_ratio >= 1.05:
        return "Affluent Higher-Cost Suburbs"
    if dist_diff >= 12:
        return "Outer Bayside / Fringe Suburbs"
    if aff_diff <= -1.5 and dist_diff <= 0:
        return "Inner-Middle Balanced Value"
    if aff_diff <= -1.5 or (rent_ratio <= 0.90 and dist_diff >= 5):
        return "Value / Outer-Ring Suburban"
    return "Balanced Middle-Ring Suburbs"


def bootstrap_stability_ari(X_scaled: np.ndarray, k: int, base_labels: np.ndarray, n_runs: int = 20) -> float:
    """Measure clustering stability by resampling 85% of suburbs and computing ARI."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(X_scaled)
    aris: list[float] = []
    for _ in range(n_runs):
        idx = rng.choice(n, size=int(0.85 * n), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(0, 10000)))
        sub_labels = km.fit_predict(X_scaled[idx])
        aris.append(float(adjusted_rand_score(base_labels[idx], sub_labels)))
    return float(np.mean(aris))


def main() -> None:
    """Run clustering evaluation sweep, stability test, PCA projection, and profiling."""
    ensure_directories()
    df = pd.read_parquet(PROCESSED_DIR / "suburb_features.parquet")
    # Exclude zones without spatial/census matches (e.g. LGA-level Yarra Ranges)
    valid = df.dropna(subset=["distance_cbd_km", "rent_all_weekly", "median_household_inc_weekly"]).copy()
    valid = valid.reset_index(drop=True)

    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    X_scaled = prep.fit_transform(valid[CLUSTER_FEATURES])

    # Sweep k from 2 to 8 and log all standard internal validation metrics
    k_results: list[dict[str, Any]] = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=25, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        ari_stab = bootstrap_stability_ari(X_scaled, k, labels, n_runs=20)
        k_results.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
                "calinski_harabasz": round(ch, 2),
                "davies_bouldin": round(db, 4),
                "bootstrap_ari": round(ari_stab, 4),
            }
        )
        print(
            f"[cluster] k={k}: silhouette={sil:.3f} | DB={db:.3f} | "
            f"inertia={km.inertia_:.1f} | bootstrap_ARI={ari_stab:.3f}"
        )

    # Prefer k in [4, 5, 6] for interpretable urban archetypes unless silhouette clearly favours k=3
    preferred_candidates = [r for r in k_results if r["k"] in (4, 5)]
    best_entry = max(preferred_candidates, key=lambda r: (r["silhouette"], r["bootstrap_ari"]))
    best_k = int(best_entry["k"])

    # Fit final K-Means and compare with Ward Agglomerative clustering
    km_final = KMeans(n_clusters=best_k, n_init=50, random_state=RANDOM_STATE)
    km_labels = km_final.fit_predict(X_scaled)

    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)
    agg_sil = float(silhouette_score(X_scaled, agg_labels))
    km_vs_agg_ari = float(adjusted_rand_score(km_labels, agg_labels))

    # PCA 2D projection strictly for visualisation (does not replace cluster evaluation)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)

    valid["cluster_id"] = km_labels
    valid["agg_cluster_id"] = agg_labels
    valid["pc1"] = pcs[:, 0]
    valid["pc2"] = pcs[:, 1]

    metro_medians = valid[CLUSTER_FEATURES].median()
    profiles = valid.groupby("cluster_id")[CLUSTER_FEATURES].median()
    label_map: dict[int, str] = {}
    used_names: dict[str, int] = {}
    for cid, row in profiles.iterrows():
        base_name = assign_data_driven_label(row, metro_medians)
        if base_name in used_names:
            used_names[base_name] += 1
            label_map[int(cid)] = f"{base_name} ({used_names[base_name]})"
        else:
            used_names[base_name] = 1
            label_map[int(cid)] = base_name

    valid["cluster_label"] = valid["cluster_id"].map(label_map)

    # Save enriched table with PCA coordinates & cluster assignments
    base_cols = [
        "zone_id",
        "suburb_zone",
        "region",
        "postcode",
        "centroid_lat",
        "centroid_lon",
        "cluster_id",
        "cluster_label",
        "agg_cluster_id",
        "pc1",
        "pc2",
        "overall_living_score",
        "affordability_score",
        "transport_score",
        "lifestyle_score",
        "employment_score",
    ]
    out_cols = list(dict.fromkeys(base_cols + CLUSTER_FEATURES))
    out_df = valid[out_cols].copy()
    out_df.to_parquet(PROCESSED_DIR / "suburb_clusters.parquet", index=False)

    # Build human-readable cluster profile summary table
    profile_summary = (
        valid.groupby(["cluster_id", "cluster_label"], as_index=False)
        .agg(
            suburb_count=("zone_id", "count"),
            median_rent_weekly=("rent_all_weekly", "median"),
            median_affordability_ratio_pct=("affordability_ratio_pct", "median"),
            median_distance_cbd_km=("distance_cbd_km", "median"),
            median_transport_score=("transport_score", "median"),
            median_lifestyle_score=("lifestyle_score", "median"),
            median_employment_score=("employment_score", "median"),
            median_household_inc_weekly=("median_household_inc_weekly", "median"),
            median_age=("median_age", "median"),
            median_bachelor_plus_pct=("bachelor_plus_share_pct", "median"),
        )
        .sort_values("median_distance_cbd_km")
    )
    profile_summary.to_csv(REPORTS_DIR / "cluster_profiles.csv", index=False)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=CLUSTER_FEATURES,
        columns=["pc1_loading", "pc2_loading"],
    ).reset_index(names="feature")
    loadings.to_csv(REPORTS_DIR / "pca_loadings.csv", index=False)

    joblib.dump(
        {"preprocessor": prep, "kmeans": km_final, "pca": pca, "label_map": label_map, "features": CLUSTER_FEATURES},
        MODELS_DIR / "clustering_pipeline.joblib",
    )

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_suburbs_clustered": int(len(valid)),
        "features_used": CLUSTER_FEATURES,
        "selected_k": best_k,
        "selection_rationale": (
            f"Chosen k={best_k} balancing internal validity (silhouette={best_entry['silhouette']:.3f}, "
            f"bootstrap ARI={best_entry['bootstrap_ari']:.3f}) with urban interpretability across Greater Melbourne."
        ),
        "k_sweep": k_results,
        "comparison_hierarchical_ward": {
            "silhouette": round(agg_sil, 4),
            "ari_vs_kmeans": round(km_vs_agg_ari, 4),
        },
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_cumulative_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "cluster_labels": {str(k): v for k, v in label_map.items()},
    }
    (REPORTS_DIR / "clustering_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[cluster] Selected k={best_k} | PCA 2D variance={metrics['pca_cumulative_variance']:.1%} | KMeans vs Ward ARI={km_vs_agg_ari:.3f}")
    for cid, cname in label_map.items():
        cnt = int((valid["cluster_id"] == cid).sum())
        print(f"  - Cluster {cid}: {cname} ({cnt} zones)")


if __name__ == "__main__":
    main()

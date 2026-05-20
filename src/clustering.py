"""Clustering analysis: K-Means++ vs DBSCAN with Silhouette comparison."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")


def sector_clustering(
    df: pd.DataFrame,
    sector_name: str,
    n_clusters: int = 3,
    eps_val: float = 0.5,
    min_samples: int = 10,
    random_state: int = 42,
) -> np.ndarray:
    """Run K-Means++ and DBSCAN on a sector's data, return the better labels.

    The winner is chosen by Silhouette score (higher is better). DBSCAN labels
    are only considered if at least two distinct clusters were produced.

    Returns the cluster_id array of the winning algorithm — designed to be
    appended to the original dataframe as a feature-enrichment column.
    """
    print(f"\n--- {sector_name} Sector Clustering Analysis ---")
    X = df.values

    kmeans = KMeans(
        n_clusters=n_clusters, init="k-means++", n_init="auto", random_state=random_state
    )
    kmeans_labels = kmeans.fit_predict(X)
    kmeans_score = silhouette_score(X, kmeans_labels)
    print(f"K-Means++ (k={n_clusters}) Silhouette Score: {kmeans_score:.4f}")

    dbscan = DBSCAN(eps=eps_val, min_samples=min_samples)
    dbscan_labels = dbscan.fit_predict(X)

    if len(set(dbscan_labels)) > 1:
        dbscan_score = silhouette_score(X, dbscan_labels)
        print(
            f"DBSCAN (eps={eps_val}, min_samples={min_samples}) "
            f"Silhouette Score: {dbscan_score:.4f}"
        )
    else:
        dbscan_score = -1
        print(
            f"DBSCAN could not form sufficient clusters "
            f"(only {len(set(dbscan_labels))} label found)."
        )

    if kmeans_score > dbscan_score:
        print(f"Result: K-Means++ performed better on {sector_name} data.")
        return kmeans_labels

    print(f"Result: DBSCAN performed better on {sector_name} data.")
    return dbscan_labels

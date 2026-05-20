"""Local Outlier Factor (LOF) anomaly scoring for feature enrichment."""

from __future__ import annotations

import pandas as pd
from sklearn.neighbors import LocalOutlierFactor


def add_lof_score(
    df: pd.DataFrame,
    target_col: str,
    sector_name: str,
    n_neighbors: int = 20,
) -> pd.DataFrame:
    """Compute LOF scores (excluding the target) and append as 'lof_score'.

    The target column is excluded so the score reflects only behavioral
    features, not the label itself.

    LOF's `negative_outlier_factor_` is close to -1 for typical points and
    becomes increasingly negative for outliers.
    """
    print(f"\n--- {sector_name} Sector: LOF Anomaly Detection ---")

    X = df.drop(target_col, axis=1).values

    lof = LocalOutlierFactor(n_neighbors=n_neighbors)
    lof.fit_predict(X)

    df["lof_score"] = lof.negative_outlier_factor_

    print(
        f"Highest anomaly score (lowest negative value): {df['lof_score'].min():.2f}"
    )
    return df

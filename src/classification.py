"""Classification model comparison: original vs feature-enriched data."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ENRICHED_FEATURES = ["cluster_id", "matches_churn_rule", "lof_score"]


def _default_models(random_state: int = 42) -> dict:
    return {
        "LogReg (Baseline)": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "SVM (RBF)": SVC(kernel="rbf", probability=False, random_state=random_state),
    }


def compare_models(
    df: pd.DataFrame,
    target_col: str,
    sector_name: str,
    cv_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare 6 classifiers on original vs enriched feature sets.

    Each model is wrapped in an imbalanced-learn Pipeline with SMOTE applied
    only within training folds (no test-set leakage). Stratified k-fold CV
    preserves class balance in each split. F1-score is the primary metric.

    Returns a DataFrame summarizing F1 on original features, F1 on enriched
    features, and the relative change as a percentage.
    """
    print(f"\n{'=' * 55}")
    print(f"{sector_name} Sector: Model Performance Comparison")
    print(f"{'=' * 55}")

    y = df[target_col].values

    original_cols = [
        col for col in df.columns
        if col not in ENRICHED_FEATURES and col != target_col
    ]

    X_original = df[original_cols].values
    X_enriched = df.drop(target_col, axis=1).values

    models = _default_models(random_state)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    results = []

    for name, model in models.items():
        print(f"[{sector_name}] Training and evaluating {name}...")

        pipeline = ImbPipeline(
            [
                ("smote", SMOTE(random_state=random_state)),
                ("model", model),
            ]
        )

        # n_jobs=1 avoids Windows multiprocessing-spawn errors
        score_orig = cross_validate(
            pipeline, X_original, y, cv=cv, scoring=["f1"], n_jobs=1
        )
        f1_orig = np.mean(score_orig["test_f1"])

        score_rich = cross_validate(
            pipeline, X_enriched, y, cv=cv, scoring=["f1"], n_jobs=1
        )
        f1_rich = np.mean(score_rich["test_f1"])

        delta = (f1_rich - f1_orig) * 100

        results.append(
            {
                "Model": name,
                "F1 (Original)": f1_orig,
                "F1 (Enriched)": f1_rich,
                "Change (%)": delta,
            }
        )

    df_results = pd.DataFrame(results)
    df_results["F1 (Original)"] = df_results["F1 (Original)"].map("{:.4f}".format)
    df_results["F1 (Enriched)"] = df_results["F1 (Enriched)"].map("{:.4f}".format)
    df_results["Change (%)"] = df_results["Change (%)"].map("{:+.2f}%".format)

    print("\n", df_results.to_string(index=False), "\n")
    return df_results

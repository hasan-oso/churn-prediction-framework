"""Association rule mining with FP-Growth for feature enrichment."""

from __future__ import annotations

import warnings
from typing import Iterable

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

warnings.filterwarnings("ignore")


def association_rules_enrichment(
    df_raw: pd.DataFrame,
    df_numeric: pd.DataFrame,
    continuous_cols: Iterable[str],
    target_col: str,
    sector_name: str,
    min_support: float = 0.05,
    min_confidence: float = 0.5,
    top_n_rules: int = 3,
) -> pd.DataFrame:
    """Mine churn-targeting rules with FP-Growth and add a binary feature.

    Continuous columns are first quartile-binned (Low/Mid/High/VeryHigh).
    The top-N rules by Lift whose consequent equals the target are used to
    flag customers — those matching any rule get `matches_churn_rule = 1`.

    Returns df_numeric with the new column appended.
    """
    print(f"\n--- {sector_name} Sector: FP-Growth Association Analysis ---")

    df_cat = df_raw.copy()
    for col in continuous_cols:
        if col in df_cat.columns:
            df_cat[col + "_Grup"] = pd.qcut(
                df_cat[col].rank(method="first"),
                q=4,
                labels=["Dusuk", "Orta", "Yuksek", "CokYuksek"],
            )
            df_cat.drop(col, axis=1, inplace=True)

    df_bool = pd.get_dummies(df_cat).astype(bool)

    target_column = [col for col in df_bool.columns if target_col in col][-1]

    frequent_itemsets = fpgrowth(df_bool, min_support=min_support, use_colnames=True)
    rules = association_rules(
        frequent_itemsets, metric="confidence", min_threshold=min_confidence
    )

    target_rules = rules[rules["consequents"] == frozenset({target_column})]
    target_rules = target_rules.sort_values(by="lift", ascending=False)

    df_numeric["matches_churn_rule"] = 0

    if not target_rules.empty:
        best_rule = target_rules.iloc[0]
        print(
            f"Highest-risk profile found! "
            f"(Lift: {best_rule['lift']:.2f}, Confidence: {best_rule['confidence']:.2f})"
        )
        print(f"Rule: {set(best_rule['antecedents'])} --> Churn")

        for _, row in target_rules.head(top_n_rules).iterrows():
            antecedent_cols = list(row["antecedents"])
            matched = df_bool[antecedent_cols].all(axis=1)
            df_numeric.loc[matched, "matches_churn_rule"] = 1

        flagged = df_numeric["matches_churn_rule"].sum()
        print(f"Customers matching the rules: {flagged} / {len(df_numeric)}")
    else:
        print("No strong target-directed rule found at the current thresholds.")

    return df_numeric

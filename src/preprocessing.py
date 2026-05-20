"""Data loading and preprocessing utilities."""

from __future__ import annotations

import os
from typing import Iterable

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_datasets(
    telco_path: str = "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    bank_path: str = "../data/Bank Customer Churn Prediction.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the IBM Telco and Bank Customer Churn datasets.

    Drops the customerID column and converts blank TotalCharges entries
    to numeric (filled with 0) for the Telco dataset.
    """
    if not os.path.exists(telco_path) or not os.path.exists(bank_path):
        raise FileNotFoundError(
            f"CSV files not found. Expected:\n  - {telco_path}\n  - {bank_path}"
        )

    df_telco_raw = pd.read_csv(telco_path)
    df_telco = df_telco_raw.drop("customerID", axis=1).copy()
    df_telco["TotalCharges"] = pd.to_numeric(
        df_telco["TotalCharges"], errors="coerce"
    ).fillna(0)

    df_bank = pd.read_csv(bank_path).copy()

    return df_telco, df_bank


def prepare_numeric(df: pd.DataFrame, continuous_cols: Iterable[str]) -> pd.DataFrame:
    """Encode categorical columns and standardize continuous columns.

    - object dtypes (or any column with <=4 unique values) are label-encoded.
    - columns listed in continuous_cols are standardized via StandardScaler.

    Distance-based algorithms (LOF, DBSCAN) require standardized inputs to
    work correctly, which is why this step matters.
    """
    df_copy = df.copy()
    le = LabelEncoder()

    for col in df_copy.columns:
        if df_copy[col].dtype == "object" or len(df_copy[col].unique()) <= 4:
            df_copy[col] = le.fit_transform(df_copy[col].astype(str))

    valid_cont_cols = [c for c in continuous_cols if c in df_copy.columns]
    if valid_cont_cols:
        scaler = StandardScaler()
        df_copy[valid_cont_cols] = scaler.fit_transform(df_copy[valid_cont_cols])

    return df_copy


# Sector-specific continuous variable definitions
TELCO_CONTINUOUS = ["tenure", "MonthlyCharges", "TotalCharges"]
BANK_CONTINUOUS = ["credit_score", "age", "tenure", "balance", "estimated_salary"]

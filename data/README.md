# Datasets

This folder contains the two real-world datasets used in the six-stage data mining pipeline.

## 1. IBM Telco Customer Churn — `WA_Fn-UseC_-Telco-Customer-Churn.csv`

- **Source:** IBM Sample Data Sets / Kaggle
- **Rows:** 7,043
- **Columns:** 21
- **Target variable:** `Churn` (Yes/No)
- **Domain:** Telecommunications subscribers

## 2. Bank Customer Churn — `Bank Customer Churn Prediction.csv`

- **Source:** Kaggle
- **Rows:** 10,000
- **Columns:** 14
- **Target variable:** `churn` / `Exited` (0/1)
- **Domain:** Retail banking customers

## Preprocessing

Both datasets are loaded and preprocessed in `notebooks/Musteri_Kaybi_Projesi.ipynb`:

- Drop ID columns (`customerID`, `customer_id`)
- Convert `TotalCharges` from string to numeric (handle blank strings with `pd.to_numeric(..., errors='coerce')`)
- Label-encode categorical variables
- Standard-scale continuous variables for distance-based algorithms (LOF, DBSCAN)

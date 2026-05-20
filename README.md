# Cross-Sector Customer Churn Prediction
### A Multi-Stage Data Mining Framework

**Languages:** **English** · [Türkçe](README.tr.md) · [العربية](README.ar.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Academic-success.svg)]()

---

## Overview

This research project investigates customer churn prediction not just by answering *"who will leave?"* but also *"why are they leaving?"*, *"what hidden customer profiles exist?"*, and *"is the data misleading us?"*. Most existing literature jumps directly to a classification model — this work proposes a six-stage data mining pipeline that combines **unsupervised** and **supervised** learning, then verifies its conclusions through statistical paradox analysis.

The framework is applied to **two different industries** — telecommunications and banking — to test its generalizability.

---

## Table of Contents

- [Methodology](#methodology)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Key Results](#key-results)
- [Technical Highlights](#technical-highlights)
- [Citation](#citation)
- [License](#license)
- [Author](#author)

---

## Methodology

The pipeline is organized into six sequential stages:

| Stage | Step | Techniques |
|:-----:|------|-----------|
| **1** | Data loading & preprocessing | `LabelEncoder`, `StandardScaler`, missing-value handling |
| **2** | Clustering analysis | **K-Means++** vs **DBSCAN** (Silhouette score comparison) |
| **3** | Association rules | **FP-Growth** (Support, Confidence, Lift) |
| **4** | Anomaly detection | **LOF** (Local Outlier Factor) |
| **5** | Classification & comparison | Logistic Regression, Decision Tree, Naive Bayes, Random Forest, **AdaBoost**, SVM (RBF) — with **SMOTE** + Stratified 5-Fold CV |
| **6** | Validation & visualization | **Simpson's Paradox** analysis, Confusion Matrix, Feature Importance |

The unsupervised stages (2–4) produce three new features — `cluster_id`, `matches_churn_rule`, and `lof_score` — which are appended to the original data. The classification stage then measures whether this **feature enrichment** improves the F1-Score.

---

## Datasets

| Dataset | Rows | Columns | Target | Source |
|---------|-----:|--------:|--------|--------|
| IBM Telco Customer Churn | 7,043 | 21 | `Churn` | Kaggle |
| Bank Customer Churn | 10,000 | 14 | `churn` / `Exited` | Kaggle |

See [`data/README.md`](data/README.md) for details.

---

## Project Structure

```
Veri_Madenciligi_Projesi/
├── data/                       # Raw CSV datasets
│   ├── Bank Customer Churn Prediction.csv
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── README.md
├── notebooks/
│   └── Musteri_Kaybi_Projesi.ipynb   # Main analysis (6-stage pipeline)
├── docs/
│   ├── Musteri_Kaybi_Projesi.pdf     # Project report
│   ├── Musteri_Kaybi_Projesi_Yedek.pdf
│   └── images/                       # Result figures
├── src/                        # Reusable Python modules
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── association.py
│   ├── anomaly.py
│   └── classification.py
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md / README.tr.md / README.ar.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/HasanOso/Veri_Madenciligi_Projesi.git
cd Veri_Madenciligi_Projesi
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

Launch Jupyter and run the notebook end-to-end:

```bash
jupyter notebook notebooks/Musteri_Kaybi_Projesi.ipynb
```

Or run all cells from the command line:

```bash
jupyter nbconvert --to notebook --execute notebooks/Musteri_Kaybi_Projesi.ipynb
```

---

## Key Results

### Clustering (Silhouette Score)

| Sector | K-Means++ (k=3) | DBSCAN |
|--------|----------------:|-------:|
| Telecom | 0.1725 | Insufficient clusters |
| Banking | 0.5910 | Insufficient clusters |

In both sectors, DBSCAN could not form meaningful clusters because of the **curse of dimensionality** (Euclidean distance loses meaning in high-dimensional spaces). K-Means++ became the dominant clustering method for downstream feature enrichment.

### Association Rules (FP-Growth)

| Sector | Strongest churn rule | Lift |
|--------|---------------------|------:|
| Telecom | `Fiber optic` + `OnlineSecurity=No` + `TechSupport=No` + `LowTenure` → Churn | **2.93** |
| Banking | `Female` + `Age=VeryHigh` → Exited | **2.46** |

### Classification — F1-Score (Original vs Enriched)

| Model | Telecom (Orig) | Telecom (Enriched) | Banking (Orig) | Banking (Enriched) |
|-------|---------------:|-------------------:|---------------:|-------------------:|
| LogReg (Baseline) | 0.6261 | 0.6213 | 0.4845 | 0.4841 |
| Decision Tree | 0.5102 | 0.4995 | 0.5093 | 0.4963 |
| Naive Bayes | 0.6093 | 0.6067 | 0.4103 | **0.4221** |
| Random Forest | 0.5792 | 0.5765 | 0.5790 | 0.5647 |
| **AdaBoost** | 0.6265 | **0.6309** | 0.5804 | **0.5839** |
| SVM (RBF) | 0.6133 | **0.6181** | 0.2948 | 0.2948 |

**Honest finding:** Feature enrichment did *not* universally improve F1. The expected +8–12% gain was not realized; only AdaBoost and SVM showed consistent (small) positive gains. This is a meaningful negative result — engineered features are not always beneficial, and their value depends heavily on the underlying model.

### Simpson's Paradox

The general correlation between `MonthlyCharges` and `Churn` is positive on the full dataset, but **subgroup analysis** by `InternetService` shows the relationship weakens significantly for DSL customers. This finding cautions against applying one pricing strategy across all customer segments.

---

## Technical Highlights

- **SMOTE applied only to training folds** — no test-set contamination, no data leakage.
- **Stratified 5-Fold Cross-Validation** preserves the churn ratio in each split.
- `n_jobs=1` used intentionally to avoid Windows multiprocessing-spawn errors in `cross_validate`.
- Continuous variables binned with `pd.qcut(rank(method='first'))` to avoid duplicate-edge errors in `qcut`.
- All experiments seeded with `random_state=42` for reproducibility.

---

## Citation

If you use this work in academic research, please cite via [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{oso2026churn,
  author       = {Hasan Oso},
  title        = {Cross-Sector Customer Churn Prediction: A Multi-Stage Data Mining Framework},
  year         = {2026},
  howpublished = {\url{https://github.com/HasanOso/Veri_Madenciligi_Projesi}},
  note         = {Data Mining Course Project}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

**Hasan Oso** — Student No: 230212925
*Data Mining (Veri Madenciliği) Course Project*

GitHub: [@HasanOso](https://github.com/HasanOso)

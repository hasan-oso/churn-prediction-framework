"""
Cross-Sector Customer Churn Prediction Framework
=================================================

A reusable Python package implementing a six-stage data mining pipeline:
1. Preprocessing
2. Clustering (K-Means++ vs DBSCAN)
3. Association Rules (FP-Growth)
4. Anomaly Detection (LOF)
5. Classification Comparison (with SMOTE)
6. Simpson's Paradox Validation

Author : Hasan Oso (Student No: 230212925)
Course : Veri Madenciligi (Data Mining)
License: MIT
"""

from .preprocessing import prepare_numeric, load_datasets
from .clustering import sector_clustering
from .association import association_rules_enrichment
from .anomaly import add_lof_score
from .classification import compare_models

__version__ = "1.0.0"
__author__ = "Hasan Oso"

__all__ = [
    "prepare_numeric",
    "load_datasets",
    "sector_clustering",
    "association_rules_enrichment",
    "add_lof_score",
    "compare_models",
]

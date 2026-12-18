"""Classification and EF-regression metrics (malignant = positive class)."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def _safe_auc(target: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(target, score)) if np.unique(target).size == 2 else float("nan")


def _safe_ap(target: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(target, score)) if np.unique(target).size == 2 else float("nan")


def classification_metrics(target, probability, threshold: float = 0.5) -> dict[str, float]:
    target = np.asarray(target, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float64)
    predicted = (probability >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "auc": _safe_auc(target, probability),
        "ap": _safe_ap(target, probability),
        "accuracy": float(accuracy_score(target, predicted)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "threshold": float(threshold),
    }


def regression_metrics(true_ef, predicted_ef) -> dict[str, float]:
    true_ef = np.asarray(true_ef, dtype=np.float64)
    predicted_ef = np.asarray(predicted_ef, dtype=np.float64)
    error = predicted_ef - true_ef
    low_ef = (true_ef <= 50).astype(np.int64)
    low_ef_score = -predicted_ef
    try:
        pearson = float(pearsonr(true_ef, predicted_ef).statistic)
    except Exception:
        pearson = float("nan")
    try:
        spearman = float(spearmanr(true_ef, predicted_ef).statistic)
    except Exception:
        spearman = float("nan")
    return {
        "mae": float(mean_absolute_error(true_ef, predicted_ef)),
        "rmse": float(math.sqrt(mean_squared_error(true_ef, predicted_ef))),
        "r2": float(r2_score(true_ef, predicted_ef)),
        "pearson": pearson,
        "spearman": spearman,
        "mean_error": float(error.mean()),
        "low_ef_auc": _safe_auc(low_ef, low_ef_score),
        "low_ef_ap": _safe_ap(low_ef, low_ef_score),
    }

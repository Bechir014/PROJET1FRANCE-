"""Binary failure metrics emphasizing missed failures."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(
    y_true,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int | list[list[int]]]:
    """Calculate ranking, thresholded, and false-negative metrics."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    y_pred = (np.asarray(probabilities) >= threshold).astype(int)
    truth = np.asarray(y_true, dtype=int)
    matrix = confusion_matrix(truth, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(truth, y_pred, zero_division=0)),
        "recall": float(recall_score(truth, y_pred, zero_division=0)),
        "f1": float(f1_score(truth, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "pr_auc": float(average_precision_score(truth, probabilities)),
        "false_negatives": int(fn),
        "confusion_matrix": matrix.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "true_positives": int(tp),
    }


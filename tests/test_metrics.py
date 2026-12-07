import numpy as np
import pytest

from predictive_maintenance.metrics import calculate_metrics


def test_metrics_include_false_negatives_and_confusion_matrix():
    result = calculate_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.8, 0.4, 0.9]),
        threshold=0.5,
    )

    assert result["false_negatives"] == 1
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert 0 <= result["roc_auc"] <= 1
    assert 0 <= result["pr_auc"] <= 1


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        calculate_metrics([0, 1], np.array([0.1, 0.9]), threshold=1.1)


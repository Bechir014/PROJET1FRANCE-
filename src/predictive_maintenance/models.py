"""Candidate classifiers used in experiment runs."""

import logging
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

LOGGER = logging.getLogger(__name__)


def candidate_models(random_state: int, positive_weight: float) -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
    }
    try:
        from xgboost import XGBClassifier
    except (ImportError, OSError) as error:
        LOGGER.warning("XGBoost is unavailable; skipping that candidate: %s", error)
        warnings.warn(
            "XGBoost is unavailable and was skipped; see the warning log for details.",
            RuntimeWarning,
            stacklevel=2,
        )
        return models
    models["xgboost"] = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=positive_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    return models


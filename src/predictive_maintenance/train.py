"""Train, compare, evaluate, explain, and track failure classifiers."""

import argparse
import json
import logging
import os
from pathlib import Path

import joblib
import mlflow

from predictive_maintenance.data import load_dataset, split_features_target
from predictive_maintenance.metrics import calculate_metrics
from predictive_maintenance.models import candidate_models
from predictive_maintenance.preprocessing import build_pipeline, stratified_splits

LOGGER = logging.getLogger(__name__)


def train(
    dataset_path: str | Path = "data/raw/ai4i2020.csv",
    *,
    model_dir: str | Path = "models",
    report_dir: str | Path = "reports/metrics",
    random_state: int = 42,
    threshold: float = 0.5,
) -> dict[str, object]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    model_path = Path(model_dir) / "best_model.joblib"
    metrics_path = Path(report_dir) / "test_metrics.json"
    for output_path in (model_path, metrics_path):
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    data = load_dataset(dataset_path)
    features, target = split_features_target(data)
    splits = stratified_splits(features, target, random_state=random_state)
    positive_weight = float((splits.y_train == 0).sum() / (splits.y_train == 1).sum())
    models = candidate_models(random_state, positive_weight)

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("ai4i-machine-failure")
    validation_scores: dict[str, float] = {}
    fitted_models = {}
    run_ids: dict[str, str] = {}

    for name, estimator in models.items():
        with mlflow.start_run(run_name=name):
            run_ids[name] = mlflow.active_run().info.run_id
            pipeline = build_pipeline(estimator)
            pipeline.fit(splits.X_train, splits.y_train)
            validation_probabilities = pipeline.predict_proba(splits.X_validation)[:, 1]
            validation_metrics = calculate_metrics(
                splits.y_validation,
                validation_probabilities,
                threshold=threshold,
            )
            mlflow.log_params(
                {
                    "model": name,
                    "random_state": random_state,
                    "validation_threshold": threshold,
                    "training_rows": len(splits.X_train),
                    "excluded_leakage_fields": "TWF,HDF,PWF,OSF,RNF,UDI,Product ID",
                }
            )
            mlflow.log_metrics(
                {
                    f"validation_{metric}": float(value)
                    for metric, value in validation_metrics.items()
                    if isinstance(value, (int, float))
                }
            )
            validation_scores[name] = float(validation_metrics["pr_auc"])
            fitted_models[name] = pipeline
            LOGGER.info("%s validation PR-AUC: %.4f", name, validation_scores[name])

    best_name = max(validation_scores, key=validation_scores.get)
    best_model = fitted_models[best_name]
    test_probabilities = best_model.predict_proba(splits.X_test)[:, 1]
    test_metrics = calculate_metrics(splits.y_test, test_probabilities, threshold=threshold)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "selected_model": best_name,
        "selection_metric": "validation_pr_auc",
        "validation_pr_auc": validation_scores[best_name],
        "test_metrics": test_metrics,
        "split_sizes": {
            "train": len(splits.X_train),
            "validation": len(splits.X_validation),
            "test": len(splits.X_test),
        },
        "random_state": random_state,
    }
    with model_path.open("xb") as model_file:
        joblib.dump(best_model, model_file)
    with metrics_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    with mlflow.start_run(run_id=run_ids[best_name]):
        mlflow.set_tag("selected_model", "true")
        mlflow.log_metrics(
            {
                f"test_{metric}": float(value)
                for metric, value in test_metrics.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/ai4i2020.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--report-dir", default="reports/metrics")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = train(
        args.data,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        threshold=args.threshold,
        random_state=args.random_state,
    )
    print(json.dumps(result, indent=2))


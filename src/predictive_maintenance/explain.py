"""Create global SHAP feature-importance explanations for the saved model."""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from predictive_maintenance.data import load_dataset, split_features_target


def explain(
    dataset_path: str | Path = "data/raw/ai4i2020.csv",
    model_path: str | Path = "models/best_model.joblib",
    output_path: str | Path = "reports/figures/shap_summary.png",
) -> Path:
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_file}")
    data = load_dataset(dataset_path)
    features, _ = split_features_target(data)
    model = joblib.load(model_file)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    sample = features.sample(n=min(200, len(features)), random_state=42)
    transformed = preprocessor.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = preprocessor.get_feature_names_out()
    if classifier.__class__.__module__.startswith("xgboost"):
        import xgboost as xgb

        matrix = xgb.DMatrix(transformed, feature_names=list(feature_names))
        contributions = classifier.get_booster().predict(matrix, pred_contribs=True)
        values = shap.Explanation(
            values=contributions[:, :-1],
            base_values=contributions[:, -1],
            data=transformed,
            feature_names=feature_names,
        )
    elif isinstance(classifier, RandomForestClassifier):
        explainer = shap.TreeExplainer(classifier, feature_names=feature_names)
        values = explainer(transformed)
    elif isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(
            classifier,
            transformed,
            feature_names=feature_names,
        )
        values = explainer(transformed)
    else:
        explainer = shap.Explainer(
            lambda values: classifier.predict_proba(values)[:, 1],
            transformed,
            feature_names=feature_names,
        )
        values = explainer(transformed)
    if values.values.ndim == 3:
        class_index = list(classifier.classes_).index(1)
        values = values[..., class_index]

    if not np.isfinite(values.values).all():
        raise ValueError("SHAP returned non-finite explanation values.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shap.plots.bar(values, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close()
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/ai4i2020.csv")
    parser.add_argument("--model", default="models/best_model.joblib")
    parser.add_argument("--output", default="reports/figures/shap_summary.png")
    args = parser.parse_args()
    print(explain(args.data, args.model, args.output))


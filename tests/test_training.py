import joblib
import pytest
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from predictive_maintenance.data import split_features_target
from predictive_maintenance.explain import explain
from predictive_maintenance.preprocessing import build_pipeline
from predictive_maintenance.train import train


def test_training_refuses_to_overwrite_an_existing_model(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = model_dir / "best_model.joblib"
    model_path.write_bytes(b"existing-user-artifact")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train(
            tmp_path / "missing.csv",
            model_dir=model_dir,
            report_dir=tmp_path / "reports",
        )

    assert model_path.read_bytes() == b"existing-user-artifact"


def test_training_serialization_metrics_and_shap(sample_data, tmp_path, monkeypatch):
    dataset_path = tmp_path / "ai4i.csv"
    sample_data.to_csv(dataset_path, index=False)
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports" / "metrics"
    shap_path = tmp_path / "reports" / "figures" / "shap_summary.png"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setattr(
        "predictive_maintenance.train.candidate_models",
        lambda random_state, positive_weight: {
            "logistic_regression": LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                random_state=random_state,
            )
        },
    )

    result = train(dataset_path, model_dir=model_dir, report_dir=report_dir)
    output = explain(dataset_path, model_dir / "best_model.joblib", shap_path)

    assert result["selected_model"] == "logistic_regression"
    assert set(result["test_metrics"]) >= {
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
        "false_negatives",
    }
    assert (model_dir / "best_model.joblib").is_file()
    assert (report_dir / "test_metrics.json").is_file()
    assert output == shap_path
    assert shap_path.stat().st_size > 0


def test_shap_supports_xgboost(sample_data, tmp_path):
    dataset_path = tmp_path / "ai4i.csv"
    model_path = tmp_path / "xgboost.joblib"
    output_path = tmp_path / "xgboost_shap.png"
    sample_data.to_csv(dataset_path, index=False)
    features, target = split_features_target(sample_data)
    model = build_pipeline(
        XGBClassifier(
            n_estimators=10,
            max_depth=2,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
    )
    model.fit(features, target)
    joblib.dump(model, model_path)

    result = explain(dataset_path, model_path, output_path)

    assert result == output_path
    assert output_path.stat().st_size > 0

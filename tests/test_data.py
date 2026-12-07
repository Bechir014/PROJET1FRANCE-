import pytest

from predictive_maintenance.data import (
    FEATURES,
    load_dataset,
    split_features_target,
    validate_dataset,
)


def test_uci_column_names_normalize_and_drop_leakage(sample_data, tmp_path):
    source_names = {
        "type": "Type",
        "air_temperature_k": "Air temperature [K]",
        "process_temperature_k": "Process temperature [K]",
        "rotational_speed_rpm": "Rotational speed [rpm]",
        "torque_nm": "Torque [Nm]",
        "tool_wear_min": "Tool wear [min]",
        "machine_failure": "Machine failure",
    }
    frame = sample_data.rename(columns=source_names)
    csv_path = tmp_path / "ai4i.csv"
    frame.to_csv(csv_path, index=False)
    loaded = load_dataset(csv_path)
    features, target = split_features_target(loaded)

    assert list(features.columns) == FEATURES
    assert len(target) == len(frame)
    assert not {"udi", "product_id", "twf", "hdf", "pwf", "osf", "rnf"}.intersection(
        features.columns
    )


def test_missing_required_feature_is_rejected(sample_data):
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(sample_data.drop(columns="torque_nm"))


def test_non_binary_target_is_rejected(sample_data):
    sample_data.loc[0, "machine_failure"] = 2
    with pytest.raises(ValueError, match="binary values"):
        validate_dataset(sample_data)


def test_missing_local_csv_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "missing.csv")


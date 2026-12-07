"""Dataset loading, schema validation, and leakage-safe feature selection."""

from pathlib import Path

import pandas as pd

TARGET = "machine_failure"
CATEGORICAL_FEATURES = ["type"]
NUMERIC_FEATURES = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXCLUDED_COLUMNS = {
    "udi",
    "product_id",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
}

_COLUMN_NAMES = {
    "udi": "udi",
    "product id": "product_id",
    "type": "type",
    "air temperature [k]": "air_temperature_k",
    "process temperature [k]": "process_temperature_k",
    "rotational speed [rpm]": "rotational_speed_rpm",
    "torque [nm]": "torque_nm",
    "tool wear [min]": "tool_wear_min",
    "machine failure": TARGET,
    "machine_failure": TARGET,
    "twf": "twf",
    "hdf": "hdf",
    "pwf": "pwf",
    "osf": "osf",
    "rnf": "rnf",
}


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map UCI column names to stable internal names without dropping source fields."""
    normalized = frame.copy()
    rename = {
        column: _COLUMN_NAMES.get(str(column).strip().lower(), str(column).strip().lower())
        for column in normalized.columns
    }
    return normalized.rename(columns=rename)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the source schema and target, returning a normalized copy."""
    data = normalize_columns(frame)
    required = set(FEATURES + [TARGET])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if data.empty:
        raise ValueError("Dataset must contain at least one row.")
    if data[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Required feature and target columns must not contain missing values.")

    target = pd.to_numeric(data[TARGET], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("machine_failure must contain only binary values 0 and 1.")
    data[TARGET] = target.astype("int64")

    invalid_types = sorted(set(data["type"].astype(str)) - {"L", "M", "H"})
    if invalid_types:
        raise ValueError(f"Unsupported product types: {invalid_types}")

    numeric = pd.DataFrame(
        {column: pd.to_numeric(data[column], errors="coerce") for column in NUMERIC_FEATURES}
    )
    if numeric.isna().any().any():
        raise ValueError("Numeric feature columns must contain valid numeric values.")
    data[NUMERIC_FEATURES] = numeric
    return data


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a local CSV and validate it against the AI4I feature contract."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return validate_dataset(pd.read_csv(csv_path))


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return only permitted predictors and the machine-failure label."""
    data = validate_dataset(frame)
    features = data.loc[:, FEATURES].copy()
    if EXCLUDED_COLUMNS.intersection(features.columns):
        raise ValueError("Identifier or failure-mode leakage columns entered model features.")
    return features, data[TARGET].copy()


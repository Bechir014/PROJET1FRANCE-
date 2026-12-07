"""FastAPI inference service."""

import os
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from predictive_maintenance.data import FEATURES


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0, allow_inf_nan=False)
    process_temperature_k: float = Field(gt=0, allow_inf_nan=False)
    rotational_speed_rpm: float = Field(gt=0, allow_inf_nan=False)
    torque_nm: float = Field(gt=0, allow_inf_nan=False)
    tool_wear_min: float = Field(ge=0, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    machine_failure: int
    failure_probability: float
    threshold: float


def create_app(
    model_path: str | Path | None = None,
    *,
    model=None,
    threshold: float | None = None,
) -> FastAPI:
    model_file = Path(model_path or os.environ.get("MODEL_PATH", "models/best_model.joblib"))
    if threshold is None:
        threshold = float(os.environ.get("PREDICTION_THRESHOLD", "0.5"))
    if not 0 <= threshold <= 1:
        raise ValueError("Prediction threshold must be between 0 and 1.")
    if model is not None and model_path is not None:
        raise ValueError("Pass either a model instance or model_path, not both.")
    loaded_model = model
    if loaded_model is None and model_file.is_file():
        loaded_model = joblib.load(model_file)

    app = FastAPI(title="Predictive Maintenance API", version="0.1.0")
    app.state.model = loaded_model
    app.state.threshold = threshold

    @app.get("/health")
    def health() -> dict[str, bool | str]:
        return {
            "status": "ok",
            "model_loaded": app.state.model is not None,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded; train a model first.")
        values = request.model_dump()
        row = pd.DataFrame([{feature: values[feature] for feature in FEATURES}], columns=FEATURES)
        try:
            probabilities = np.asarray(app.state.model.predict_proba(row), dtype=float)
            classes = list(app.state.model.classes_)
        except (ValueError, AttributeError, IndexError, TypeError) as error:
            raise HTTPException(status_code=500, detail="Model prediction failed.") from error
        if 1 not in classes:
            raise HTTPException(
                status_code=500,
                detail="Loaded model does not expose failure class 1.",
            )
        if probabilities.shape != (1, len(classes)):
            raise HTTPException(
                status_code=500,
                detail="Model returned an invalid probability shape.",
            )
        failure_probability = float(probabilities[0, classes.index(1)])
        if not np.isfinite(failure_probability) or not 0 <= failure_probability <= 1:
            raise HTTPException(status_code=500, detail="Model returned an invalid probability.")
        return PredictionResponse(
            machine_failure=int(failure_probability >= app.state.threshold),
            failure_probability=failure_probability,
            threshold=app.state.threshold,
        )

    return app


app = create_app()


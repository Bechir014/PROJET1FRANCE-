import numpy as np
from fastapi.testclient import TestClient

from predictive_maintenance.api import create_app


class StubModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        assert list(frame.columns) == [
            "type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
        ]
        return np.array([[0.2, 0.8]])


class InvalidProbabilityModel(StubModel):
    def predict_proba(self, frame):
        return np.array([0.2, 0.8])


def test_health_and_prediction():
    client = TestClient(create_app(model=StubModel(), threshold=0.6))
    response = client.post(
        "/predict",
        json={
            "type": "M",
            "air_temperature_k": 300.1,
            "process_temperature_k": 310.2,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40.2,
            "tool_wear_min": 100,
        },
    )

    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert response.status_code == 200
    assert response.json()["machine_failure"] == 1
    assert response.json()["failure_probability"] == 0.8


def test_invalid_request_is_rejected():
    client = TestClient(create_app(model=StubModel()))
    response = client.post(
        "/predict",
        json={
            "type": "X",
            "air_temperature_k": 300,
            "process_temperature_k": 310,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 10,
        },
    )

    assert response.status_code == 422


def test_invalid_model_probability_shape_returns_server_error():
    client = TestClient(create_app(model=InvalidProbabilityModel()))
    response = client.post(
        "/predict",
        json={
            "type": "L",
            "air_temperature_k": 300,
            "process_temperature_k": 310,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 10,
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Model returned an invalid probability shape."


def test_model_absence_returns_service_unavailable():
    client = TestClient(create_app(model_path="missing-model.joblib"))
    response = client.post(
        "/predict",
        json={
            "type": "L",
            "air_temperature_k": 300,
            "process_temperature_k": 310,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 10,
        },
    )

    assert response.status_code == 503


import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.data import FEATURES, TARGET


@pytest.fixture
def sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    count = 100
    data = pd.DataFrame(
        {
            "type": np.resize(np.array(["L", "M", "H"]), count),
            "air_temperature_k": rng.normal(300, 2, count),
            "process_temperature_k": rng.normal(310, 2, count),
            "rotational_speed_rpm": rng.integers(1200, 2000, count),
            "torque_nm": rng.normal(40, 8, count),
            "tool_wear_min": rng.integers(0, 250, count),
            TARGET: np.resize(np.array([0] * 9 + [1]), count),
            "udi": np.arange(count),
            "product_id": [f"L{i:05}" for i in range(count)],
            "twf": np.zeros(count, dtype=int),
            "hdf": np.zeros(count, dtype=int),
            "pwf": np.zeros(count, dtype=int),
            "osf": np.zeros(count, dtype=int),
            "rnf": np.zeros(count, dtype=int),
        }
    )
    assert list(data.loc[:, FEATURES].columns) == FEATURES
    return data


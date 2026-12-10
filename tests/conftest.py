import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pytest

from fedge.config import DataConfig
from fedge.data.dataset import build_federated_data


@pytest.fixture(scope="session")
def small_data():
    return build_federated_data(DataConfig(n_clients=3, days_per_client=7), seed=0)

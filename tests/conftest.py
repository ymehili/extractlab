import numpy as np
import pytest

from extractlab.data import split_dataset
from extractlab.models import train_victim


@pytest.fixture(scope="session")
def split():
    return split_dataset("digits", seed=0)


@pytest.fixture(scope="session")
def victim(split):
    return train_victim(split.victim_x, split.victim_y, split.num_classes, epochs=15, seed=0)


@pytest.fixture
def probs():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(10) * 0.5, size=200)
    return p


@pytest.fixture
def images():
    return np.random.default_rng(1).random((200, 8, 8)).astype(np.float32)

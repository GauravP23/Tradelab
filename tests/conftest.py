import numpy as np
import pytest

from tradelab.data import generate_synthetic


@pytest.fixture(scope="session")
def frame():
    return generate_synthetic(rows=800, seed=123)


@pytest.fixture(scope="session")
def long_frame():
    return generate_synthetic(rows=1_500, seed=7)


@pytest.fixture()
def uptrend_signal(frame):
    return np.ones(len(frame))

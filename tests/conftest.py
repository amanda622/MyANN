"""Shared fixtures: dataset paths and a small fast training config."""

from __future__ import annotations

from pathlib import Path

import pytest

from myann import TrainConfig

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def iris_csv() -> str:
    return str(DATA_DIR / "iris.csv")


@pytest.fixture
def regression_csv() -> str:
    return str(DATA_DIR / "regression.csv")


@pytest.fixture
def fast_config() -> TrainConfig:
    """A small config so tests train in well under a second."""
    return TrainConfig(hidden_layer_sizes=(16,), epochs=60, patience=60, verbose=False)

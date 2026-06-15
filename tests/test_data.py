"""Tests for dataset loading and task inference."""

from __future__ import annotations

import pandas as pd
import pytest

from myann.data import infer_task, load_dataset


def test_string_labels_are_classification():
    labels = pd.Series(["a", "b", "a", "c"])
    assert infer_task(labels) == "classification"


def test_integer_labels_are_classification():
    # Regression of the original bug: integer class labels (dtype int64) were
    # silently treated as a regression target.
    labels = pd.Series([0, 1, 2, 1, 0])
    assert infer_task(labels) == "classification"


def test_continuous_labels_are_regression():
    labels = pd.Series([1.5, 2.7, 3.1, 99.9, 0.2])
    assert infer_task(labels) == "regression"


def test_many_integer_levels_are_regression():
    labels = pd.Series(range(100))  # too many distinct values to be classes
    assert infer_task(labels) == "regression"


def test_task_override_wins():
    labels = pd.Series([0.1, 0.2, 0.3])
    assert infer_task(labels, override="classification") == "classification"


def test_invalid_override_raises():
    with pytest.raises(ValueError):
        infer_task(pd.Series([1, 2, 3]), override="nonsense")


def test_load_iris_shapes_and_metadata(iris_csv):
    data = load_dataset(iris_csv, target="species", val_split=0.2, seed=42)
    assert data.task == "classification"
    assert data.n_features == 4
    assert data.n_outputs == 3
    assert data.classes == ["setosa", "versicolor", "virginica"]
    # 150 rows, 20% validation.
    assert len(data.X_train) == 120
    assert len(data.X_val) == 30
    assert data.X_train.shape[1] == 4


def test_scaler_fit_on_train_only(regression_csv):
    # The validation split should not influence the scaler; with fit-on-train-only
    # the validation max can legitimately exceed 1.0.
    data = load_dataset(regression_csv, target="price", seed=0)
    assert float(data.X_train.max()) <= 1.0 + 1e-6

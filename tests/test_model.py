"""End-to-end tests for the MyANN estimator."""

from __future__ import annotations

import pytest

from myann import MyANN, TrainConfig


@pytest.fixture
def iris_model(iris_csv):
    config = TrainConfig(hidden_layer_sizes=(32, 16), epochs=300, patience=30, verbose=False)
    return MyANN(config).fit(iris_csv, target="species")


def test_classification_reaches_good_accuracy(iris_model):
    assert iris_model.evaluate()["accuracy"] > 0.8


def test_predict_returns_known_class_label(iris_model):
    label = iris_model.predict(
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    )
    assert label == "setosa"


def test_predict_proba_rows_sum_to_one(iris_model):
    proba = iris_model.predict_proba(
        {"sepal_length": 6.0, "sepal_width": 3.0, "petal_length": 4.5, "petal_width": 1.5}
    )
    assert proba.shape == (1, 3)
    assert proba.sum() == pytest.approx(1.0, abs=1e-5)


def test_predict_batch_returns_list(iris_model):
    rows = [
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
        {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
    ]
    preds = iris_model.predict(rows)
    assert isinstance(preds, list)
    assert len(preds) == 2


def test_regression_loss_decreases(regression_csv):
    config = TrainConfig(hidden_layer_sizes=(16, 8), epochs=200, patience=200, verbose=False)
    model = MyANN(config).fit(regression_csv, target="price")
    assert model.task == "regression"
    # First-epoch loss should be much higher than the final (best) loss.
    assert model.history["val_loss"][0] > model.history["val_loss"][-1]


def test_save_load_round_trip_is_identical(iris_model, tmp_path):
    sample = {"sepal_length": 6.2, "sepal_width": 2.9, "petal_length": 4.3, "petal_width": 1.3}
    before = iris_model.predict(sample)
    proba_before = iris_model.predict_proba(sample)

    path = tmp_path / "model.pt"
    iris_model.save(str(path))
    reloaded = MyANN.load(str(path))

    assert reloaded.predict(sample) == before
    assert reloaded.predict_proba(sample) == pytest.approx(proba_before, abs=1e-6)
    assert reloaded.classes_ == iris_model.classes_


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        MyANN().predict({"x": 1.0})

"""Tests for the command-line interface."""

from __future__ import annotations

import json

from myann.cli import main


def test_train_then_predict(iris_csv, tmp_path, capsys):
    out = tmp_path / "iris.pt"
    rc = main(
        ["train", "--data", iris_csv, "--target", "species",
         "--epochs", "150", "--quiet", "--out", str(out)]
    )
    assert rc == 0
    assert out.exists()

    metrics_file = out.with_suffix(".metrics.json")
    assert metrics_file.exists()
    metrics = json.loads(metrics_file.read_text())
    assert metrics["task"] == "classification"
    assert metrics["accuracy"] > 0.8

    capsys.readouterr()  # clear training output
    rc = main(
        ["predict", "--model", str(out), "--input",
         '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}']
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out.strip()) == "setosa"


def test_predict_regression_value(regression_csv, tmp_path, capsys):
    out = tmp_path / "reg.pt"
    main(
        ["train", "--data", regression_csv, "--target", "price",
         "--epochs", "150", "--quiet", "--out", str(out)]
    )
    capsys.readouterr()
    main(["predict", "--model", str(out), "--input", '{"feature1":50.0,"feature2":50.0}'])
    value = json.loads(capsys.readouterr().out.strip())
    assert isinstance(value, float)
    assert 250 < value < 350  # true value is 3*50 + 2*50 + 50 = 300

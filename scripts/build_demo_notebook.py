"""Build and execute notebooks/demo.ipynb from source cells.

Keeps the notebook reproducible: edit the cells here, re-run this script, and the
notebook is regenerated with fresh outputs.

    python scripts/build_demo_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent

CELLS = [
    ("md", """# MyANN demo

A walk-through of the `myann` library on two tabular problems:

1. **Classification** — predicting Iris species.
2. **Regression** — predicting a price from two features.

Each shows training with early stopping, evaluation, diagnostic plots, and
saving/loading a model."""),
    ("code", """%matplotlib inline
import matplotlib.pyplot as plt

from myann import MyANN, TrainConfig
from myann import plotting"""),
    ("md", "## 1. Classification — Iris\n\nTrain a small MLP. The task is inferred "
            "automatically from the target column."),
    ("code", """config = TrainConfig(
    hidden_layer_sizes=(50, 25), epochs=300, patience=20, verbose=False
)
clf = MyANN(config)
clf.fit("../data/iris.csv", target="species")

print("task:", clf.task)
print("classes:", clf.classes_)
print("validation:", clf.evaluate())"""),
    ("md", "### Learning curves"),
    ("code", """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
plotting.plot_loss(clf.history, ax=ax1)
plotting.plot_accuracy(clf.history, ax=ax2)
plt.tight_layout()
plt.show()"""),
    ("md", "### Classification report and a single prediction"),
    ("code", """print(clf.classification_report())

sample = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
print("prediction:", clf.predict(sample))
print("probabilities:", clf.predict_proba(sample).round(4))"""),
    ("md", "## 2. Regression — synthetic price\n\nThe target is "
            "`3*feature1 + 2*feature2 + 50 + noise`, so a good model reaches an RMSE "
            "near the noise level (~10)."),
    ("code", """config = TrainConfig(
    hidden_layer_sizes=(16, 8), epochs=400, patience=30, verbose=False
)
reg = MyANN(config)
reg.fit("../data/regression.csv", target="price")

print("task:", reg.task)
print("validation:", reg.evaluate())"""),
    ("md", "### Diagnostics: loss, predicted-vs-true, residuals"),
    ("code", """import torch

val = reg._data
with torch.no_grad():
    y_pred = reg.net(val.X_val).view(-1).numpy()
y_true = val.y_val.numpy()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
plotting.plot_loss(reg.history, ax=axes[0])
plotting.plot_predictions(y_true, y_pred, ax=axes[1])
plotting.plot_residuals(y_true, y_pred, ax=axes[2])
plt.tight_layout()
plt.show()"""),
    ("code", """print("predict (feature1=50, feature2=50, true≈300):",
      round(reg.predict({"feature1": 50.0, "feature2": 50.0}), 2))"""),
    ("md", "## 3. Save and load\n\nA saved artifact bundles the weights, the scaler, "
            "and the label encoder, so a reloaded model predicts identically."),
    ("code", """clf.save("../models/iris_demo.pt")
reloaded = MyANN.load("../models/iris_demo.pt")
print("same prediction after reload:", reloaded.predict(sample) == clf.predict(sample))"""),
]


def main() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(src) if kind == "md" else new_code_cell(src) for kind, src in CELLS
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    out = ROOT / "notebooks" / "demo.ipynb"
    NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(out.parent)}}).execute()
    nbformat.write(nb, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

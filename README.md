# MyANN — a small, Keras-style deep-learning library on PyTorch

A compact neural-network library for **tabular** classification and regression.
You give it a CSV and a target column; it builds, trains, evaluates, saves, and
serves predictions from a multi-layer perceptron. The training framework
(layer building, mini-batch loop, early stopping, persistence) is implemented
from PyTorch primitives rather than relying on a high-level API like Keras — the
point is to show *how* the moving parts of model training fit together.

![CI](https://github.com/amanda622/MyANN/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Add a live demo or write-up link here if you deploy/publish one.

---

## What this project demonstrates

| Skill | Where to look |
| --- | --- |
| **Deep-learning fundamentals** | `network.py` (dynamic MLP), `training.py` (mini-batch loop, early stopping) |
| **PyTorch (`nn.Module`, optimizers, `DataLoader`)** | `network.py`, `training.py` |
| **Clean architecture / separation of concerns** | one job per module — see the table below |
| **A usable Python package + CLI** | `pyproject.toml` console script → `myann train` / `myann predict` |
| **Reproducible ML (scaling, splits, seeds, persistence)** | `data.py`, `persistence.py` |
| **Testing** | `tests/` — 25 tests: data, network, metrics, model, CLI |
| **Packaging, Docker, CI** | `pyproject.toml`, `Dockerfile`, `.github/workflows/ci.yml` |

## Architecture

The original project was a single 460-line class that did everything. This
version splits that one job into focused modules, each independently testable:

```
            ┌─────────────┐
   CSV  →   │   data.py   │  load, infer task, scale (train-only), split → Dataset
            └──────┬──────┘
                   ▼
            ┌─────────────┐     ┌──────────────┐
            │  model.py   │ ──► │  network.py  │  build_mlp() → MLP that emits logits
            │  (MyANN)    │     └──────────────┘
            │  the public │     ┌──────────────┐
            │  estimator  │ ──► │ training.py  │  mini-batch loop + early stopping
            └──────┬──────┘     └──────────────┘
                   │            ┌──────────────┐
                   ├──────────► │persistence.py│  save/load one .pt artifact
                   │            └──────────────┘
                   │            ┌──────────────┐
                   └──────────► │ metrics.py / │  evaluation + (optional) plots
                                │ plotting.py  │
                                └──────────────┘
```

| Module | Responsibility |
| --- | --- |
| `config.py` | `TrainConfig` dataclass — all hyperparameters as one value |
| `data.py` | CSV → scaled, split, tensor-ready `Dataset`; task inference |
| `network.py` | `build_mlp()` — dynamic layers/dropout, outputs **logits** |
| `training.py` | `train()` — mini-batch loop, early stopping, history |
| `model.py` | `MyANN` — the user-facing `fit`/`predict`/`evaluate`/`save`/`load` |
| `metrics.py` | accuracy, RMSE, MAE, classification report |
| `plotting.py` | loss/accuracy curves, residuals, scatter (matplotlib isolated here) |
| `persistence.py` | save/load weights + scaler + encoder as one artifact |
| `cli.py` | `myann train` / `myann predict` |

## Quickstart

> **Python note:** PyTorch publishes wheels for Python ≤ 3.13, so use a
> **3.11–3.13** environment (the Docker image and CI use 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Library API

```python
from myann import MyANN, TrainConfig

model = MyANN(TrainConfig(hidden_layer_sizes=(50, 25), epochs=300))
model.fit("data/iris.csv", target="species")

model.predict({"sepal_length": 5.1, "sepal_width": 3.5,
               "petal_length": 1.4, "petal_width": 0.2})   # -> 'setosa'
model.predict_proba({...})                                 # -> array of class probabilities
model.evaluate()                                           # -> {'accuracy': 0.97}
model.save("models/iris.pt")
MyANN.load("models/iris.pt")
```

The task (classification vs. regression) is inferred from the target column, or
you can force it with `fit(..., task="classification")`.

### Command line

```bash
# Classification
myann train --data data/iris.csv --target species --out models/iris.pt
myann predict --model models/iris.pt \
  --input '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
# -> "setosa"

# Regression (synthetic dataset, regenerate with `python scripts/make_regression_data.py`)
myann train --data data/regression.csv --target price --out models/reg.pt
myann predict --model models/reg.pt --input '{"feature1":50.0,"feature2":50.0}'
# -> ~300.0
```

Training writes the model artifact plus a sibling `*.metrics.json`.

## Results

Trained with defaults on the bundled datasets (held-out 20% validation):

| Dataset | Task | Metric |
| --- | --- | --- |
| Iris | 3-class classification | **accuracy ≈ 0.97** |
| `regression.csv` | regression | **RMSE ≈ 10.0**, MAE ≈ 7.6 |

(The synthetic regression target is `3·f1 + 2·f2 + 50 + 𝒩(0, 10)`, so an RMSE
near 10 means the model recovered the signal and is left only with the noise.)

See [`notebooks/demo.ipynb`](notebooks/demo.ipynb) for both tasks with learning
curves and diagnostic plots.

## Testing

```bash
pytest          # 25 tests
ruff check .    # lint
```

## Docker

No web server or database here (this is a library + CLI, unlike my FastAPI
projects), so there's no `docker-compose` — just a CLI image:

```bash
docker build -t myann:latest .
docker run --rm myann:latest train --data data/iris.csv --target species --out /tmp/iris.pt
```

## Design notes (what changed from the original)

This started as a school exercise (`legacy/ann.py`). Turning it into a library
meant fixing real correctness issues, not just reorganizing files:

- **Task auto-detection was broken for integer labels.** The check
  `labels.dtype == 'int'` is never true (pandas reports `'int64'`), so
  integer-coded classes were silently trained as a regression. Rewritten in
  `data.py:infer_task`, with an explicit `task=` override and a test.
- **`batch_size` was ignored** — the original ran full-batch gradient descent
  every epoch. `training.py` now uses a real `DataLoader`.
- **Double activation.** The network applied softmax/sigmoid *and* fed a
  logit-expecting loss (`CrossEntropyLoss`/`BCEWithLogitsLoss`) on top. Now the
  network emits **logits**; probabilities are produced only at predict time
  (`predict_proba`).
- **Data leakage.** The scaler was fit on the full dataset; it's now fit on the
  training split only.
- **Removed dead TensorFlow/Keras code** that saved an *unrelated* Keras model
  instead of the trained PyTorch one. Replaced with real artifact save/load.

**Possible next steps:** learning-rate scheduling, more layer types, and a
deployable inference service.

## License

MIT — see [LICENSE](LICENSE).

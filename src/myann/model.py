"""The user-facing estimator: a small, Keras-style wrapper over the parts.

``MyANN`` ties together :mod:`myann.data`, :mod:`myann.network` and
:mod:`myann.training`, then exposes ``fit`` / ``predict`` / ``predict_proba`` /
``evaluate`` / ``save`` / ``load``. It deliberately holds little logic of its own
— each step lives in its dedicated module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import TrainConfig
from .data import Dataset, load_dataset
from .metrics import classification_report_text, mae, rmse
from .network import build_mlp
from .training import train

# Accepted shapes for a prediction request.
Rows = dict[str, Any] | pd.Series | pd.DataFrame | list[dict[str, Any]]


class MyANN:
    """A multi-layer perceptron for tabular classification or regression."""

    def __init__(self, config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()
        self.net: torch.nn.Module | None = None
        self.task: str | None = None
        self.feature_names: list[str] | None = None
        self.classes_: list[str] | None = None
        self.history: dict[str, list[float]] | None = None
        self._scaler = None
        self._label_encoder = None
        self._data: Dataset | None = None  # kept for evaluate(); not persisted

    # -- training -----------------------------------------------------------
    def fit(self, csv_path: str, target: str, task: str = "auto") -> MyANN:
        """Train on ``csv_path`` predicting ``target`` and return ``self``."""
        data = load_dataset(
            csv_path, target, task=task, val_split=self.config.val_split, seed=self.config.seed
        )
        self.net = build_mlp(
            data.n_features, self.config.hidden_layer_sizes, data.n_outputs, self.config.activation
        )
        self.history = train(self.net, data, self.config)

        self.task = data.task
        self.feature_names = data.feature_names
        self.classes_ = data.classes
        self._scaler = data.scaler
        self._label_encoder = data.label_encoder
        self._data = data
        return self

    # -- prediction ---------------------------------------------------------
    def _logits(self, rows: Rows) -> torch.Tensor:
        if self.net is None or self._scaler is None:
            raise RuntimeError("Model is not trained. Call fit() or load() first.")
        frame = _to_frame(rows)
        scaled = self._scaler.transform(frame[self.feature_names].to_numpy(dtype="float32"))
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(scaled, dtype=torch.float32))

    def predict(self, rows: Rows) -> Any:
        """Predict labels (classification) or values (regression).

        Returns a scalar for a single row and a list for multiple rows.
        """
        single = isinstance(rows, dict)
        logits = self._logits(rows)
        if self.task == "classification":
            idx = torch.argmax(logits, dim=1).cpu().numpy()
            out = list(self._label_encoder.inverse_transform(idx))
        else:
            out = logits.view(-1).cpu().tolist()
        return out[0] if single else out

    def predict_proba(self, rows: Rows) -> np.ndarray:
        """Class probabilities of shape (n_rows, n_classes). Classification only."""
        if self.task != "classification":
            raise ValueError("predict_proba() is only available for classification models.")
        probs = torch.softmax(self._logits(rows), dim=1)
        return probs.cpu().numpy()

    # -- evaluation ---------------------------------------------------------
    def evaluate(self) -> dict[str, float]:
        """Compute headline validation metrics on the held-out split."""
        if self._data is None:
            raise RuntimeError("evaluate() needs a freshly fitted model (state not persisted).")
        data = self._data
        self.net.eval()
        with torch.no_grad():
            logits = self.net(data.X_val)
        if self.task == "classification":
            preds = torch.argmax(logits, dim=1)
            acc = float((preds == data.y_val).float().mean())
            return {"accuracy": acc}
        y_true = data.y_val.cpu().numpy()
        y_pred = logits.view(-1).cpu().numpy()
        return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred)}

    def classification_report(self) -> str:
        """Per-class precision/recall/F1 on the validation split."""
        if self.task != "classification" or self._data is None:
            raise ValueError("classification_report() needs a fitted classification model.")
        data = self._data
        self.net.eval()
        with torch.no_grad():
            preds = torch.argmax(self.net(data.X_val), dim=1).cpu().numpy()
        return classification_report_text(data.y_val.cpu().numpy(), preds, self.classes_)

    # -- persistence (thin pass-through to keep one import surface) ----------
    def save(self, path: str) -> None:
        """Persist the trained model to ``path`` (see :mod:`myann.persistence`)."""
        from .persistence import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path: str) -> MyANN:
        """Load a model previously saved with :meth:`save`."""
        from .persistence import load_model

        return load_model(path)


def _to_frame(rows: Rows) -> pd.DataFrame:
    """Normalize the accepted input shapes into a DataFrame with named columns."""
    if isinstance(rows, dict):
        return pd.DataFrame([rows])
    if isinstance(rows, pd.Series):
        return rows.to_frame().T
    if isinstance(rows, pd.DataFrame):
        return rows.copy()
    if isinstance(rows, list):
        return pd.DataFrame(rows)
    raise TypeError("rows must be a dict, list of dicts, pandas Series, or DataFrame.")

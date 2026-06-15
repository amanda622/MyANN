"""Load a CSV into a scaled, split, tensor-ready bundle for training.

One job: given a CSV path and the target column, produce a :class:`Dataset`.
This is also where the original task-detection bug is fixed (integer class
labels were silently treated as a regression target).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# A numeric target with at most this many distinct, whole-number values is
# treated as classification rather than regression.
_MAX_CLASSES_FOR_INT_TARGET = 20


@dataclass
class Dataset:
    """Everything the training loop and predictor need about the data."""

    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    task: str  # "classification" | "regression"
    n_features: int
    n_outputs: int  # number of classes, or 1 for regression
    feature_names: list[str]
    classes: list[str] | None  # decoded class names, or None for regression
    scaler: MinMaxScaler
    label_encoder: LabelEncoder | None


def infer_task(labels: pd.Series, override: str = "auto") -> str:
    """Decide whether ``labels`` describe a classification or regression target.

    ``override`` may be ``"classification"`` or ``"regression"`` to skip
    inference. Non-numeric targets are always classification. A numeric target
    is classification only when every value is a whole number and there are few
    distinct values; otherwise it is regression.
    """
    if override in ("classification", "regression"):
        return override
    if override != "auto":
        raise ValueError(
            f"task must be 'auto', 'classification', or 'regression', got {override!r}"
        )

    if not is_numeric_dtype(labels):
        return "classification"

    clean = labels.dropna()
    all_whole = bool((clean == clean.round()).all())
    if all_whole and clean.nunique() <= _MAX_CLASSES_FOR_INT_TARGET:
        return "classification"
    return "regression"


def load_dataset(
    csv_path: str,
    target: str,
    task: str = "auto",
    val_split: float = 0.2,
    seed: int = 42,
) -> Dataset:
    """Read ``csv_path`` and return a ready-to-train :class:`Dataset`.

    Features are min-max scaled using statistics from the **training split only**
    (the original code fit the scaler on the full dataset, leaking validation
    information). Classification targets are label-encoded and stratified across
    the split.
    """
    frame = pd.read_csv(csv_path)
    if target not in frame.columns:
        raise ValueError(f"target column {target!r} not found in {csv_path}")

    features = frame.drop(columns=[target])
    raw_labels = frame[target]
    feature_names = list(features.columns)
    resolved_task = infer_task(raw_labels, task)

    label_encoder: LabelEncoder | None = None
    classes: list[str] | None = None
    if resolved_task == "classification":
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(raw_labels)
        classes = [str(c) for c in label_encoder.classes_]
        n_outputs = len(classes)
        stratify = labels
    else:
        labels = raw_labels.to_numpy(dtype="float32")
        n_outputs = 1
        stratify = None

    X_train_raw, X_val_raw, y_train_arr, y_val_arr = train_test_split(
        features.to_numpy(dtype="float32"),
        labels,
        test_size=val_split,
        random_state=seed,
        stratify=stratify,
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)

    y_dtype = torch.long if resolved_task == "classification" else torch.float32
    return Dataset(
        X_train=torch.tensor(X_train, dtype=torch.float32),
        y_train=torch.tensor(y_train_arr, dtype=y_dtype),
        X_val=torch.tensor(X_val, dtype=torch.float32),
        y_val=torch.tensor(y_val_arr, dtype=y_dtype),
        task=resolved_task,
        n_features=len(feature_names),
        n_outputs=n_outputs,
        feature_names=feature_names,
        classes=classes,
        scaler=scaler,
        label_encoder=label_encoder,
    )

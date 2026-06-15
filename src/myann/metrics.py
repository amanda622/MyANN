"""Evaluation metrics, kept free of any plotting or model state."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
)


def accuracy_from_logits(logits: torch.Tensor, y_true: torch.Tensor) -> float:
    """Fraction of correct predictions, given class logits of shape (N, C)."""
    preds = torch.argmax(logits, dim=1)
    return float(accuracy_score(y_true.cpu().numpy(), preds.cpu().numpy()))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(mean_absolute_error(y_true, y_pred))


def classification_report_text(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str] | None = None
) -> str:
    """Precision/recall/F1 report as a printable string."""
    return classification_report(y_true, y_pred, target_names=classes)

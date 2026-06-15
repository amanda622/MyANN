"""Optional visualizations, isolated so the core trains headless.

Importing this module pulls in matplotlib/seaborn; the rest of the library does
not, so training and the CLI work in environments without a display backend.
Each function draws on the current axes and returns it, leaving ``show`` to the
caller (e.g. a notebook).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_loss(history: dict[str, list[float]], ax: plt.Axes | None = None) -> plt.Axes:
    """Plot training and validation loss across epochs."""
    ax = ax or plt.gca()
    epochs = range(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="train loss")
    ax.plot(epochs, history["val_loss"], label="val loss")
    ax.set(xlabel="epoch", ylabel="loss", title="Training & validation loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_accuracy(history: dict[str, list[float]], ax: plt.Axes | None = None) -> plt.Axes:
    """Plot training and validation accuracy (classification history only)."""
    if "accuracy" not in history:
        raise ValueError("History has no accuracy series (was this a regression run?).")
    ax = ax or plt.gca()
    epochs = range(1, len(history["accuracy"]) + 1)
    ax.plot(epochs, history["accuracy"], label="train acc")
    ax.plot(epochs, history["val_accuracy"], label="val acc")
    ax.set(xlabel="epoch", ylabel="accuracy", title="Training & validation accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, ax: plt.Axes | None = None
) -> plt.Axes:
    """Scatter true vs. predicted values with an ideal y=x reference line."""
    ax = ax or plt.gca()
    ax.scatter(y_true, y_pred, alpha=0.6)
    lo, hi = float(np.min(y_true)), float(np.max(y_true))
    ax.plot([lo, hi], [lo, hi], "r--", label="ideal")
    ax.set(xlabel="true", ylabel="predicted", title="True vs. predicted")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, ax: plt.Axes | None = None) -> plt.Axes:
    """Histogram of residuals (true - predicted) for a regression model."""
    ax = ax or plt.gca()
    sns.histplot(np.asarray(y_true) - np.asarray(y_pred), kde=True, ax=ax)
    ax.set(xlabel="residual (true - predicted)", title="Residual distribution")
    ax.grid(True, alpha=0.3)
    return ax

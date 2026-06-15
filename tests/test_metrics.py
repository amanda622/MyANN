"""Tests for the metric helpers."""

from __future__ import annotations

import numpy as np
import torch

from myann.metrics import accuracy_from_logits, mae, rmse


def test_rmse_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])  # one error of 2
    assert rmse(y_true, y_pred) == np.sqrt(4 / 3)


def test_mae_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 1.0])  # errors 1 and 2
    assert mae(y_true, y_pred) == 1.0


def test_accuracy_from_logits():
    logits = torch.tensor([[2.0, 0.0], [0.0, 3.0], [5.0, 1.0]])  # argmax -> 0, 1, 0
    y_true = torch.tensor([0, 1, 1])  # last is wrong
    assert accuracy_from_logits(logits, y_true) == 2 / 3

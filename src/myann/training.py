"""The training loop: mini-batch gradient descent with early stopping.

Separated from the model so the loop is easy to read and test on its own. Unlike
the original, it actually uses ``batch_size`` (the original ran full-batch every
epoch and ignored the parameter) and never mutates the train/val tensors.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import TrainConfig
from .data import Dataset
from .metrics import accuracy_from_logits

_LOSSES: dict[str, type[nn.Module]] = {
    "mse": nn.MSELoss,
    "mae": nn.L1Loss,
    "cross_entropy": nn.CrossEntropyLoss,
}

_OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
}


def make_criterion(loss: str) -> nn.Module:
    """Return the loss module for ``loss`` (expects logits for cross_entropy)."""
    try:
        return _LOSSES[loss]()
    except KeyError:
        raise ValueError(f"Unsupported loss {loss!r}. Choose from {sorted(_LOSSES)}.") from None


def make_optimizer(name: str, params, learning_rate: float | None):
    """Return the optimizer for ``name``, using its default LR when unset."""
    try:
        factory = _OPTIMIZERS[name]
    except KeyError:
        raise ValueError(
            f"Unsupported optimizer {name!r}. Choose from {sorted(_OPTIMIZERS)}."
        ) from None
    if learning_rate is not None:
        return factory(params, lr=learning_rate)
    if name == "sgd":  # SGD has no usable default LR
        return factory(params, lr=0.01)
    return factory(params)


def _loss_for_batch(criterion: nn.Module, logits: torch.Tensor, y: torch.Tensor, task: str):
    """Apply ``criterion`` with the right output shape for the task."""
    if task == "regression":
        return criterion(logits.view(-1), y)
    return criterion(logits, y)


def train(net: nn.Module, data: Dataset, config: TrainConfig) -> dict[str, list[float]]:
    """Train ``net`` in place on ``data`` and return the metric history.

    Tracks training/validation loss every epoch (plus accuracy for
    classification), stops early after ``config.patience`` epochs without a new
    best validation loss, and restores the best weights before returning.
    """
    torch.manual_seed(config.seed)
    loss_name = config.resolve_loss(data.task)
    criterion = make_criterion(loss_name)
    optimizer = make_optimizer(config.optimizer, net.parameters(), config.learning_rate)

    loader = DataLoader(
        TensorDataset(data.X_train, data.y_train),
        batch_size=config.batch_size,
        shuffle=True,
    )

    history: dict[str, list[float]] = {"loss": [], "val_loss": []}
    if data.task == "classification":
        history["accuracy"] = []
        history["val_accuracy"] = []

    best_val_loss = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        net.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = _loss_for_batch(criterion, net(xb), yb, data.task)
            loss.backward()
            optimizer.step()

        train_loss, train_acc = _evaluate(net, criterion, data.X_train, data.y_train, data.task)
        val_loss, val_acc = _evaluate(net, criterion, data.X_val, data.y_val, data.task)
        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if data.task == "classification":
            history["accuracy"].append(train_acc)
            history["val_accuracy"].append(val_acc)

        if config.verbose and epoch % 10 == 0:
            _log_epoch(epoch, config.epochs, train_loss, val_loss, val_acc, data.task)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(net.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                if config.verbose:
                    print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.6f}).")
                break

    net.load_state_dict(best_state)
    return history


def _evaluate(
    net: nn.Module, criterion: nn.Module, X: torch.Tensor, y: torch.Tensor, task: str
) -> tuple[float, float]:
    """Return (loss, accuracy) for ``net`` on ``X``/``y`` without tracking grads."""
    net.eval()
    with torch.no_grad():
        logits = net(X)
        loss = float(_loss_for_batch(criterion, logits, y, task))
        acc = accuracy_from_logits(logits, y) if task == "classification" else 0.0
    return loss, acc


def _log_epoch(
    epoch: int, total: int, train_loss: float, val_loss: float, val_acc: float, task: str
) -> None:
    msg = f"Epoch {epoch}/{total} - loss: {train_loss:.6f} - val_loss: {val_loss:.6f}"
    if task == "classification":
        msg += f" - val_acc: {val_acc:.4f}"
    print(msg)

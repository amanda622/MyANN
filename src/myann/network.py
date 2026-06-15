"""The neural-network architecture: a plain multi-layer perceptron.

This module has exactly one job — turn a layer specification into a PyTorch
module. The network outputs **raw logits** (no final softmax/sigmoid); turning
logits into probabilities is the predictor's job, and the loss functions used
during training expect logits anyway. This avoids the double-activation bug in
the original implementation.
"""

from __future__ import annotations

import torch.nn as nn

from .config import LayerSpec

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


def make_activation(name: str) -> nn.Module:
    """Return a fresh activation module for ``name``."""
    try:
        return _ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(
            f"Unsupported activation {name!r}. Choose from {sorted(_ACTIVATIONS)}."
        ) from None


def build_mlp(
    n_features: int,
    hidden_layer_sizes: LayerSpec,
    n_outputs: int,
    activation: str = "relu",
) -> nn.Sequential:
    """Build an MLP that maps ``n_features`` inputs to ``n_outputs`` logits.

    ``hidden_layer_sizes`` is read left to right: a positive entry adds a hidden
    ``Linear`` layer of that width followed by ``activation``; a negative entry
    adds a ``Dropout`` layer with ``p = -entry`` (e.g. ``-0.3`` -> 30% dropout).
    """
    layers: list[nn.Module] = []
    in_dim = n_features
    for size in hidden_layer_sizes:
        if size > 0:
            layers.append(nn.Linear(in_dim, int(size)))
            layers.append(make_activation(activation))
            in_dim = int(size)
        elif size < 0:
            layers.append(nn.Dropout(p=float(-size)))
        # size == 0 is a no-op, mirroring "no layer here".

    layers.append(nn.Linear(in_dim, n_outputs))  # final logits, no activation
    return nn.Sequential(*layers)

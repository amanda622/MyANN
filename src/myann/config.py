"""Hyperparameter configuration for training a :class:`~myann.model.MyANN`."""

from __future__ import annotations

from dataclasses import dataclass

# A hidden-layer spec is a tuple where a positive value adds a Linear layer of
# that width and a negative value adds a Dropout layer with p = -value
# (e.g. -0.3 -> Dropout(p=0.3)). See ``myann.network.build_mlp``.
LayerSpec = tuple[float, ...]


@dataclass
class TrainConfig:
    """All knobs needed to train a model, with sensible defaults.

    Replaces the original 12-argument constructor so the model object itself
    stays small and the hyperparameters travel as one value.
    """

    hidden_layer_sizes: LayerSpec = (50, 25)
    activation: str = "relu"
    # "auto" resolves to cross_entropy for classification, mse for regression.
    loss: str = "auto"
    optimizer: str = "adam"
    learning_rate: float | None = None  # None -> optimizer's own default
    batch_size: int = 32
    epochs: int = 300
    patience: int = 10
    val_split: float = 0.2
    seed: int = 42
    verbose: bool = True

    def resolve_loss(self, task: str) -> str:
        """Return the concrete loss name for ``task`` (resolving ``"auto"``)."""
        if self.loss != "auto":
            return self.loss
        return "cross_entropy" if task == "classification" else "mse"

"""Save and load a trained model as a single self-contained artifact.

This replaces the original TensorFlow/Keras ``.h5`` helpers, which saved an
*unrelated* Keras model rather than the trained PyTorch one. The artifact bundles
the network weights, the architecture needed to rebuild it, and the fitted
preprocessing objects, so a loaded model can predict immediately.
"""

from __future__ import annotations

from dataclasses import asdict

import torch

from .config import TrainConfig


def save_model(model, path: str) -> None:
    """Write ``model`` (a fitted :class:`~myann.model.MyANN`) to ``path``."""
    if model.net is None:
        raise RuntimeError("Cannot save an untrained model. Call fit() first.")
    artifact = {
        "config": asdict(model.config),
        "task": model.task,
        "feature_names": model.feature_names,
        "classes": model.classes_,
        "n_features": len(model.feature_names),
        "n_outputs": len(model.classes_) if model.classes_ else 1,
        "state_dict": model.net.state_dict(),
        "scaler": model._scaler,
        "label_encoder": model._label_encoder,
    }
    torch.save(artifact, path)


def load_model(path: str):
    """Rebuild a ready-to-predict :class:`~myann.model.MyANN` from ``path``."""
    from .model import MyANN
    from .network import build_mlp

    artifact = torch.load(path, weights_only=False)
    config = TrainConfig(**artifact["config"])

    model = MyANN(config)
    model.task = artifact["task"]
    model.feature_names = artifact["feature_names"]
    model.classes_ = artifact["classes"]
    model._scaler = artifact["scaler"]
    model._label_encoder = artifact["label_encoder"]
    model.net = build_mlp(
        artifact["n_features"], config.hidden_layer_sizes, artifact["n_outputs"], config.activation
    )
    model.net.load_state_dict(artifact["state_dict"])
    model.net.eval()
    return model

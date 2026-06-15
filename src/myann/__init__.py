"""MyANN — a small, Keras-style deep-learning library built on PyTorch.

Public API:
    >>> from myann import MyANN, TrainConfig
    >>> model = MyANN(TrainConfig(epochs=300)).fit("data/iris.csv", target="species")
    >>> model.predict({"sepal_length": 5.1, "sepal_width": 3.5,
    ...                 "petal_length": 1.4, "petal_width": 0.2})
    'setosa'
"""

from __future__ import annotations

from .config import TrainConfig
from .model import MyANN

__version__ = "1.0.0"
__all__ = ["MyANN", "TrainConfig", "__version__"]

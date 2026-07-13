"""Inference engine interface for the models layer.

Defines the abstract :class:`InferenceEngine` contract. The runtime depends
only on this interface, so any ML backend (PyTorch, TorchScript, ONNX Runtime,
TensorRT) can be substituted without changes.

See ``docs/architecture/design_pattern.md`` -> "Model Agnostic".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class InferenceEngine(ABC):
    """Abstract base class for model inference backends.

    An inference engine accepts an input tensor (a window of biosignal data)
    and returns a prediction. The interface is deliberately minimal so it can
    wrap any framework.
    """

    @property
    def is_loaded(self) -> bool:
        """``True`` when a model has been loaded and is ready for inference."""
        return True

    @abstractmethod
    def load(self, path: Optional[str] = None) -> None:
        """Load a model artifact from *path*.

        For engines that do not require an artifact (e.g. a dummy engine),
        *path* may be ``None``.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run inference on input *x*.

        Parameters
        ----------
        x:
            Input array. For a single window this is typically shaped
            ``(window_size, n_channels)``. Engines may add a batch dimension
            internally.

        Returns
        -------
        np.ndarray
            Model output (e.g. class probabilities or regression values).
        """
        raise NotImplementedError

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.predict(x)


__all__ = ["InferenceEngine"]

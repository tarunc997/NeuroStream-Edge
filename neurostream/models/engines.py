"""Concrete inference engine implementations.

* :class:`DummyInferenceEngine` — zero-dependency engine for testing.
* :class:`ONNXInferenceEngine` — wraps ONNX Runtime (lazy import).
* :class:`TorchScriptInferenceEngine` — wraps ``torch.jit`` (lazy import).

Each satisfies the :class:`~neurostream.models.base.InferenceEngine` interface
so the runtime is model-agnostic.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import InferenceEngine


# ---------------------------------------------------------------------------
# Dummy engine
# ---------------------------------------------------------------------------


class DummyInferenceEngine(InferenceEngine):
    """A no-op inference engine that returns deterministic pseudo-predictions.

    Useful for testing the full pipeline without a real model. The output is a
    fixed-size vector derived from the input statistics, so it is deterministic
    for a given input.

    Parameters
    ----------
    n_outputs:
        Dimensionality of the returned prediction vector.
    """

    def __init__(self, n_outputs: int = 1) -> None:
        self._n_outputs = int(n_outputs)
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, path: Optional[str] = None) -> None:
        self._loaded = True

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return np.empty(self._n_outputs, dtype=np.float32)
        # Deterministic pseudo-features: mean and std per channel, flattened.
        feats = np.concatenate([x.mean(axis=0), x.std(axis=0)])
        # Project to n_outputs via a fixed linear hash.
        if feats.shape[0] >= self._n_outputs:
            out = feats[: self._n_outputs]
        else:
            out = np.zeros(self._n_outputs, dtype=np.float32)
            out[: feats.shape[0]] = feats
        return np.tanh(out).astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX Runtime engine
# ---------------------------------------------------------------------------


class ONNXInferenceEngine(InferenceEngine):
    """Inference engine backed by ONNX Runtime.

    Parameters
    ----------
    model_path:
        Path to an ``.onnx`` model file.
    input_name:
        Name of the model's input tensor (auto-detected if omitted).

    Notes
    -----
    Requires the optional ``onnxruntime`` dependency::

        pip install neurostream-edge[onnx]
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        input_name: Optional[str] = None,
    ) -> None:
        self._model_path = model_path
        self._input_name = input_name
        self._session: Any = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, path: Optional[str] = None) -> None:  # pragma: no cover - optional dep
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is not installed. Install it with "
                "'pip install neurostream-edge[onnx]'."
            ) from exc

        if path is not None:
            self._model_path = path
        if self._model_path is None:
            raise ValueError("No model path provided.")

        self._session = ort.InferenceSession(self._model_path)
        if self._input_name is None:
            self._input_name = self._session.get_inputs()[0].name
        self._loaded = True

    def predict(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - optional dep
        if not self._loaded:
            self.load()
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[np.newaxis, ...]  # add batch dim
        outputs = self._session.run(None, {self._input_name: x})
        return outputs[0]


# ---------------------------------------------------------------------------
# TorchScript engine
# ---------------------------------------------------------------------------


class TorchScriptInferenceEngine(InferenceEngine):
    """Inference engine backed by TorchScript (``torch.jit``).

    Parameters
    ----------
    model_path:
        Path to a TorchScript ``.pt`` model file.

    Notes
    -----
    Requires the optional ``torch`` dependency::

        pip install neurostream-edge[torch]
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self._model_path = model_path
        self._model: Any = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, path: Optional[str] = None) -> None:  # pragma: no cover - optional dep
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "torch is not installed. Install it with "
                "'pip install neurostream-edge[torch]'."
            ) from exc

        if path is not None:
            self._model_path = path
        if self._model_path is None:
            raise ValueError("No model path provided.")

        self._model = torch.jit.load(self._model_path)
        self._model.eval()
        self._loaded = True

    def predict(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - optional dep
        if not self._loaded:
            self.load()
        import torch  # type: ignore[import-not-found]

        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[np.newaxis, ...]
        with torch.no_grad():
            tensor = torch.from_numpy(x)
            out = self._model(tensor)
        return out.cpu().numpy()


__all__ = [
    "DummyInferenceEngine",
    "ONNXInferenceEngine",
    "TorchScriptInferenceEngine",
]

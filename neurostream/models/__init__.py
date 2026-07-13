"""Models layer — model-agnostic inference engine abstraction.

The models layer wraps ML frameworks behind the common
:class:`~neurostream.models.base.InferenceEngine` interface so the runtime is
model-agnostic. Engines are created via the
:class:`~neurostream.models.factory.InferenceFactory` (Factory pattern).

Engines
-------
* :class:`DummyInferenceEngine` — deterministic pseudo-predictions (no deps).
* :class:`ONNXInferenceEngine` — ONNX Runtime backend (optional dep).
* :class:`TorchScriptInferenceEngine` — TorchScript backend (optional dep).
"""

from .base import InferenceEngine
from .engines import (
    DummyInferenceEngine,
    ONNXInferenceEngine,
    TorchScriptInferenceEngine,
)
from .factory import InferenceFactory

__all__ = [
    "InferenceEngine",
    "DummyInferenceEngine",
    "ONNXInferenceEngine",
    "TorchScriptInferenceEngine",
    "InferenceFactory",
]

"""Inference factory (Factory pattern).

Centralises construction of :class:`~neurostream.models.base.InferenceEngine`
instances so the runtime never contains ``if backend == "onnx"`` branching.

See ``docs/architecture/design_pattern.md`` -> "5. Factory Pattern".
"""

from __future__ import annotations

from typing import Any, Dict, Type

from .base import InferenceEngine
from .engines import (
    DummyInferenceEngine,
    ONNXInferenceEngine,
    TorchScriptInferenceEngine,
)


class InferenceFactory:
    """Factory for creating inference engines by name.

    Examples
    --------
    >>> engine = InferenceFactory.create("dummy", n_outputs=3)
    >>> engine = InferenceFactory.create("onnx", model_path="model.onnx")
    """

    _registry: Dict[str, Type[InferenceEngine]] = {
        "dummy": DummyInferenceEngine,
        "onnx": ONNXInferenceEngine,
        "onnxruntime": ONNXInferenceEngine,
        "torchscript": TorchScriptInferenceEngine,
        "torch": TorchScriptInferenceEngine,
    }

    @classmethod
    def register(cls, name: str, engine_cls: Type[InferenceEngine]) -> None:
        """Register a custom engine class under *name*."""
        cls._registry[name.lower()] = engine_cls

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> InferenceEngine:
        """Create an inference engine registered under *name*.

        Raises
        ------
        ValueError
            If *name* is not a registered backend.
        """
        key = name.lower()
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise ValueError(
                f"Unknown inference backend '{name}'. "
                f"Available: {available}."
            )
        return cls._registry[key](**kwargs)

    @classmethod
    def available(cls) -> list:
        """Return the sorted list of registered backend names."""
        return sorted(cls._registry.keys())


__all__ = ["InferenceFactory"]

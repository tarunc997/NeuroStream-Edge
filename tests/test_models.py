"""Tests for the models layer (engines + factory)."""

from __future__ import annotations

import numpy as np
import pytest

from neurostream.models import (
    DummyInferenceEngine,
    InferenceEngine,
    InferenceFactory,
)


class TestDummyInferenceEngine:
    def test_predict_shape(self):
        engine = DummyInferenceEngine(n_outputs=3)
        x = np.random.randn(100, 8).astype(np.float32)
        out = engine.predict(x)
        assert out.shape == (3,)

    def test_predict_deterministic(self):
        engine = DummyInferenceEngine(n_outputs=2)
        x = np.random.randn(50, 4).astype(np.float32)
        np.testing.assert_array_equal(engine.predict(x), engine.predict(x))

    def test_is_loaded(self):
        engine = DummyInferenceEngine()
        assert engine.is_loaded

    def test_callable(self):
        engine = DummyInferenceEngine(n_outputs=1)
        x = np.zeros((10, 2), dtype=np.float32)
        assert engine(x).shape == (1,)

    def test_empty_input(self):
        engine = DummyInferenceEngine(n_outputs=4)
        out = engine.predict(np.empty((0, 2), dtype=np.float32))
        assert out.shape == (4,)


class TestInferenceFactory:
    def test_create_dummy(self):
        engine = InferenceFactory.create("dummy", n_outputs=5)
        assert isinstance(engine, DummyInferenceEngine)
        assert isinstance(engine, InferenceEngine)

    def test_unknown_backend(self):
        with pytest.raises(ValueError):
            InferenceFactory.create("nonexistent")

    def test_available(self):
        avail = InferenceFactory.available()
        assert "dummy" in avail

    def test_register_custom(self):
        class CustomEngine(InferenceEngine):
            def load(self, path=None):
                pass

            def predict(self, x):
                return np.zeros(1)

        InferenceFactory.register("custom", CustomEngine)
        engine = InferenceFactory.create("custom")
        assert isinstance(engine, CustomEngine)

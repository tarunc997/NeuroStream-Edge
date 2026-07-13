"""Tests for the integrated Runtime (Pipeline + DI + Observer)."""

from __future__ import annotations

import time

import numpy as np

from neurostream import (
    DummyInferenceEngine,
    EventBus,
    Metrics,
    RingBuffer,
    Runtime,
    SimulatedSignalSource,
    SlidingWindowGenerator,
)
from neurostream.runtime.events import (
    INFERENCE_COMPLETED,
    RUNTIME_STARTED,
)


class TestRuntimeIntegration:
    def _build_runtime(self, **kwargs):
        source = SimulatedSignalSource(sample_rate=500.0, n_channels=4, seed=1)
        buffer = RingBuffer(capacity=2000, n_channels=4)
        window = SlidingWindowGenerator(buffer, window_size=200, stride=100)
        engine = DummyInferenceEngine(n_outputs=2)
        bus = EventBus()
        return Runtime(
            source=source,
            buffer=buffer,
            window=window,
            inference=engine,
            event_bus=bus,
            read_chunk=50,
            **kwargs,
        ), bus

    def test_run_for_produces_predictions(self):
        runtime, _ = self._build_runtime()
        preds = runtime.run_for(1.0)
        assert len(preds) > 0
        assert preds[0].shape == (2,)

    def test_start_stop(self):
        runtime, _ = self._build_runtime()
        runtime.start()
        assert runtime.is_running
        time.sleep(0.3)
        runtime.stop()
        assert not runtime.is_running
        assert len(runtime.predictions) > 0

    def test_events_published(self):
        runtime, bus = self._build_runtime()
        metrics = Metrics()
        bus.subscribe("*", metrics)
        runtime.run_for(0.5)
        assert metrics.get("inferences") > 0
        assert metrics.get("samples_received") > 0

    def test_on_prediction_callback(self):
        runtime, _ = self._build_runtime()
        received = []
        runtime.on_prediction(lambda p: received.append(p))
        runtime.run_for(0.5)
        assert len(received) > 0

    def test_context_manager(self):
        runtime, _ = self._build_runtime()
        with runtime:
            time.sleep(0.3)
        assert not runtime.is_running
        assert len(runtime.predictions) > 0

    def test_double_start_is_idempotent(self):
        runtime, _ = self._build_runtime()
        runtime.start()
        runtime.start()  # should not spawn a second thread
        time.sleep(0.2)
        runtime.stop()

"""Tests for the event system and observability (Observer pattern)."""

from __future__ import annotations

import time

import pytest

from neurostream.observability import Logger, Metrics, Profiler
from neurostream.runtime.events import (
    ALL_EVENTS,
    BUFFER_OVERFLOW,
    BUFFER_WRITE,
    Event,
    EventBus,
    INFERENCE_COMPLETED,
    INFERENCE_STARTED,
    Observer,
    SAMPLE_RECEIVED,
)


class TestEventBus:
    def test_subscribe_and_publish(self):
        bus = EventBus()
        received = []
        bus.subscribe("test", lambda e: received.append(e))
        bus.emit("test", value=42)
        assert len(received) == 1
        assert received[0].data["value"] == 42

    def test_all_events(self):
        bus = EventBus()
        received = []
        bus.subscribe(ALL_EVENTS, lambda e: received.append(e))
        bus.emit("a")
        bus.emit("b")
        assert len(received) == 2

    def test_unsubscribe(self):
        bus = EventBus()
        received = []
        obs = lambda e: received.append(e)  # noqa: E731
        bus.subscribe("x", obs)
        bus.emit("x")
        bus.unsubscribe("x", obs)
        bus.emit("x")
        assert len(received) == 1

    def test_observer_exception_isolated(self):
        bus = EventBus()

        def bad(e):
            raise RuntimeError("boom")

        good = []
        bus.subscribe("e", bad)
        bus.subscribe("e", lambda e: good.append(e))
        bus.emit("e")  # bad observer should not block good one
        assert len(good) == 1

    def test_observer_subclass(self):
        class MyObs(Observer):
            def __init__(self):
                self.events = []

            def on_event(self, event):
                self.events.append(event)

        bus = EventBus()
        obs = MyObs()
        bus.subscribe("t", obs)
        bus.emit("t")
        assert len(obs.events) == 1


class TestLogger:
    def test_logger_records(self):
        messages = []
        logger = Logger(sink=lambda msg: messages.append(msg))
        logger.on_event(Event(type="test", data={"k": "v"}))
        assert len(messages) == 1
        assert "test" in messages[0]

    def test_logger_filters(self):
        messages = []
        logger = Logger(sink=lambda m: messages.append(m), event_types=["a"])
        logger.on_event(Event(type="a"))
        logger.on_event(Event(type="b"))
        assert len(messages) == 1


class TestMetrics:
    def test_counters(self):
        metrics = Metrics()
        metrics.on_event(Event(type=SAMPLE_RECEIVED, data={"n_samples": 10}))
        metrics.on_event(Event(type=INFERENCE_COMPLETED))
        metrics.on_event(Event(type=BUFFER_OVERFLOW, data={"n_lost": 2}))
        assert metrics.get("samples_received") == 10
        assert metrics.get("inferences") == 1
        assert metrics.get("buffer_overflows") == 2

    def test_reset(self):
        metrics = Metrics()
        metrics.on_event(Event(type=SAMPLE_RECEIVED, data={"n_samples": 5}))
        metrics.reset()
        assert metrics.get("samples_received") == 0


class TestProfiler:
    def test_stage_timing(self):
        profiler = Profiler()
        t0 = time.monotonic()
        profiler.on_event(Event(type=INFERENCE_STARTED, timestamp=t0))
        time.sleep(0.01)
        profiler.on_event(
            Event(type=INFERENCE_COMPLETED, timestamp=time.monotonic())
        )
        durations = profiler.durations("inference")
        assert len(durations) == 1
        assert durations[0] > 0

    def test_summary(self):
        profiler = Profiler()
        for _ in range(5):
            t0 = time.monotonic()
            profiler.on_event(Event(type=INFERENCE_STARTED, timestamp=t0))
            profiler.on_event(
                Event(type=INFERENCE_COMPLETED, timestamp=time.monotonic())
            )
        summary = profiler.summary()
        assert "inference" in summary
        assert summary["inference"]["count"] == 5

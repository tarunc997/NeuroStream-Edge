"""Tests for the benchmarking layer."""

from __future__ import annotations

import time

import numpy as np

from neurostream.benchmarking import (
    LatencyProfiler,
    LatencyReport,
    benchmark_buffer,
    benchmark_inference,
)
from neurostream.models import DummyInferenceEngine
from neurostream.streaming import RingBuffer


class TestBenchmarkBuffer:
    def test_returns_result(self):
        buf = RingBuffer(capacity=1024, n_channels=4)
        result = benchmark_buffer(buf, batch_size=1, iterations=100, warmup=5)
        assert result.iterations == 100
        assert result.throughput > 0
        s = result.summary()
        assert s["p50_s"] >= 0
        assert s["p99_s"] >= s["p50_s"]


class TestBenchmarkInference:
    def test_returns_result(self):
        engine = DummyInferenceEngine(n_outputs=2)
        window = np.random.randn(100, 4).astype(np.float32)
        result = benchmark_inference(engine, window, iterations=50, warmup=2)
        assert result.iterations == 50
        assert result.mean_time >= 0


class TestLatencyProfiler:
    def test_context_manager(self):
        lp = LatencyProfiler("stage")
        for _ in range(10):
            with lp:
                time.sleep(0.001)
        assert lp.report.count == 10
        assert lp.report.mean > 0

    def test_measure(self):
        lp = LatencyProfiler("fn")
        lp.measure(lambda: None, iterations=20, warmup=2)
        assert lp.report.count == 20

    def test_summary(self):
        report = LatencyReport("test")
        for v in [0.1, 0.2, 0.3, 0.4, 0.5]:
            report.add(v)
        s = report.summary()
        assert s["count"] == 5
        assert abs(s["mean_s"] - 0.3) < 1e-9
        assert s["min_s"] == 0.1
        assert s["max_s"] == 0.5

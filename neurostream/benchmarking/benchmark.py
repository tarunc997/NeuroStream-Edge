"""Benchmarking utilities for individual components.

Provides functions to measure the throughput and latency of buffers, window
generators, and inference engines in isolation. This supports the project's
"observable and benchmarkable by design" principle.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..models.base import InferenceEngine
from ..streaming.base import Buffer
from ..windowing.base import WindowGenerator


@dataclass
class BenchmarkResult:
    """Container for benchmark measurements."""

    name: str
    iterations: int
    total_time: float
    per_call_times: List[float] = field(default_factory=list)

    @property
    def mean_time(self) -> float:
        return self.total_time / self.iterations if self.iterations else 0.0

    @property
    def throughput(self) -> float:
        """Operations per second."""
        return self.iterations / self.total_time if self.total_time else 0.0

    @property
    def p50(self) -> float:
        return _percentile(self.per_call_times, 50)

    @property
    def p95(self) -> float:
        return _percentile(self.per_call_times, 95)

    @property
    def p99(self) -> float:
        return _percentile(self.per_call_times, 99)

    def summary(self) -> Dict[str, float]:
        return {
            "name": self.name,
            "iterations": self.iterations,
            "total_time_s": self.total_time,
            "mean_time_s": self.mean_time,
            "throughput_ops": self.throughput,
            "p50_s": self.p50,
            "p95_s": self.p95,
            "p99_s": self.p99,
        }


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values)
    return float(np.percentile(arr, pct))


def _run(
    name: str, func: Callable[[], Any], iterations: int, warmup: int
) -> BenchmarkResult:
    for _ in range(warmup):
        func()
    times: List[float] = []
    start = time.perf_counter()
    for _ in range(iterations):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    total = time.perf_counter() - start
    return BenchmarkResult(
        name=name, iterations=iterations, total_time=total, per_call_times=times
    )


def benchmark_buffer(
    buffer: Buffer,
    batch_size: int = 1,
    iterations: int = 10000,
    warmup: int = 100,
) -> BenchmarkResult:
    """Benchmark write throughput for a :class:`Buffer`.

    Returns a :class:`BenchmarkResult` describing per-write timing.
    """
    data = np.random.randn(batch_size, buffer.n_channels).astype(buffer.dtype)

    def _write() -> None:
        buffer.write(data)

    return _run(f"buffer_write({type(buffer).__name__})", _write, iterations, warmup)


def benchmark_inference(
    engine: InferenceEngine,
    window: np.ndarray,
    iterations: int = 1000,
    warmup: int = 10,
) -> BenchmarkResult:
    """Benchmark prediction latency for an :class:`InferenceEngine`."""
    window = np.asarray(window, dtype=np.float32)

    def _predict() -> None:
        engine.predict(window)

    return _run(
        f"inference({type(engine).__name__})", _predict, iterations, warmup
    )


def benchmark_windowing(
    generator: WindowGenerator,
    iterations: int = 1000,
    warmup: int = 10,
) -> Optional[BenchmarkResult]:
    """Benchmark window generation latency for a :class:`WindowGenerator`."""
    def _next() -> None:
        generator.next()

    result = _run(
        f"windowing({type(generator).__name__})", _next, iterations, warmup
    )
    return result


__all__ = [
    "BenchmarkResult",
    "benchmark_buffer",
    "benchmark_inference",
    "benchmark_windowing",
]

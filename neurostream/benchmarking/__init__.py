"""Benchmarking layer — performance measurement and latency characterisation.

Supports the project's "observable and benchmarkable by design" principle.
Each component can be benchmarked in isolation, and end-to-end latency can be
characterised with percentile statistics.

Components
----------
* :func:`benchmark_buffer` / :func:`benchmark_inference` /
  :func:`benchmark_windowing` — per-component throughput benchmarks.
* :class:`LatencyProfiler` / :class:`LatencyReport` — latency characterisation.
"""

from .benchmark import (
    BenchmarkResult,
    benchmark_buffer,
    benchmark_inference,
    benchmark_windowing,
)
from .latency import LatencyProfiler, LatencyReport

__all__ = [
    "BenchmarkResult",
    "benchmark_buffer",
    "benchmark_inference",
    "benchmark_windowing",
    "LatencyProfiler",
    "LatencyReport",
]

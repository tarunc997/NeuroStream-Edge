"""NeuroStream-Edge — a modular runtime for continuous biosignal processing.

NeuroStream-Edge provides modular, interface-driven components for streaming,
buffering, window generation, runtime orchestration, storage, and performance
analysis of real-time biosignal inference pipelines.

Top-level convenience imports
-----------------------------
The most commonly used classes are re-exported here for brevity::

    from neurostream import Runtime, RingBuffer, SimulatedSignalSource

Sub-packages
------------
* :mod:`neurostream.acquisition`   — signal sources & adapters
* :mod:`neurostream.streaming`     — fixed-memory buffers
* :mod:`neurostream.windowing`     — sliding-window generation
* :mod:`neurostream.models`        — inference engines & factory
* :mod:`neurostream.storage`       — dataset backends
* :mod:`neurostream.runtime`       — pipeline orchestration & events
* :mod:`neurostream.observability` — logger, profiler, metrics
* :mod:`neurostream.benchmarking`  — benchmarks & latency profiling
"""

from __future__ import annotations

__version__ = "0.1.0"

# Acquisition
from .acquisition import SignalSource, SimulatedSignalSource

# Streaming
from .streaming import Buffer, DequeBuffer, RingBuffer, SharedMemoryBuffer

# Windowing
from .windowing import SlidingWindowGenerator, WindowGenerator

# Models
from .models import (
    DummyInferenceEngine,
    InferenceEngine,
    InferenceFactory,
    ONNXInferenceEngine,
    TorchScriptInferenceEngine,
)

# Storage
from .storage import BinaryStorage, MemmapStorage, StorageBackend

# Runtime
from .runtime import Event, EventBus, Observer, Runtime

# Observability
from .observability import Logger, Metrics, Profiler

# Benchmarking
from .benchmarking import (
    LatencyProfiler,
    LatencyReport,
    benchmark_buffer,
    benchmark_inference,
    benchmark_windowing,
)

__all__ = [
    "__version__",
    # Acquisition
    "SignalSource",
    "SimulatedSignalSource",
    # Streaming
    "Buffer",
    "RingBuffer",
    "DequeBuffer",
    "SharedMemoryBuffer",
    # Windowing
    "WindowGenerator",
    "SlidingWindowGenerator",
    # Models
    "InferenceEngine",
    "DummyInferenceEngine",
    "ONNXInferenceEngine",
    "TorchScriptInferenceEngine",
    "InferenceFactory",
    # Storage
    "StorageBackend",
    "MemmapStorage",
    "BinaryStorage",
    # Runtime
    "Runtime",
    "EventBus",
    "Event",
    "Observer",
    # Observability
    "Logger",
    "Profiler",
    "Metrics",
    # Benchmarking
    "LatencyProfiler",
    "LatencyReport",
    "benchmark_buffer",
    "benchmark_inference",
    "benchmark_windowing",
]

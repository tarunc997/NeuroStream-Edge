"""Observability layer — decoupled instrumentation via the Observer pattern.

Observers subscribe to runtime events and consume them independently. This
keeps logging, profiling, and metrics collection out of the runtime's hot
path.

Observers
---------
* :class:`Logger` — formats and forwards events to a logging sink.
* :class:`Profiler` — measures durations between start/complete event pairs.
* :class:`Metrics` — aggregates counters and throughput rates.
"""

from .logger import Logger
from .metrics import Metrics
from .profiler import Profiler

__all__ = [
    "Logger",
    "Profiler",
    "Metrics",
]

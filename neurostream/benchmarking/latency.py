"""Latency characterisation utilities.

Measures end-to-end and per-stage latency for a runtime pipeline, including
percentile distributions. This supports the project's "latency
characterisation" development goal for the streaming layer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np


@dataclass
class LatencyReport:
    """Statistical summary of a latency sample set (in seconds)."""

    name: str
    samples: List[float] = field(default_factory=list)

    def add(self, value: float) -> None:
        self.samples.append(float(value))

    @property
    def count(self) -> int:
        return len(self.samples)

    @property
    def mean(self) -> float:
        return float(np.mean(self.samples)) if self.samples else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self.samples)) if self.samples else 0.0

    @property
    def min(self) -> float:
        return float(np.min(self.samples)) if self.samples else 0.0

    @property
    def max(self) -> float:
        return float(np.max(self.samples)) if self.samples else 0.0

    def percentile(self, pct: float) -> float:
        if not self.samples:
            return 0.0
        return float(np.percentile(self.samples, pct))

    def summary(self) -> Dict[str, float]:
        return {
            "name": self.name,
            "count": self.count,
            "mean_s": self.mean,
            "std_s": self.std,
            "min_s": self.min,
            "max_s": self.max,
            "p50_s": self.percentile(50),
            "p95_s": self.percentile(95),
            "p99_s": self.percentile(99),
        }


class LatencyProfiler:
    """Measure latency of a callable over many invocations.

    Parameters
    ----------
    name:
        Label for the resulting :class:`LatencyReport`.

    Examples
    --------
    >>> lp = LatencyProfiler("my_stage")
    >>> for _ in range(100):
    ...     with lp:
    ...         do_work()
    >>> print(lp.report.summary())
    """

    def __init__(self, name: str = "latency") -> None:
        self._report = LatencyReport(name=name)
        self._start: Optional[float] = None

    def __enter__(self) -> "LatencyProfiler":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._start is not None:
            self._report.add(time.perf_counter() - self._start)
            self._start = None

    @property
    def report(self) -> LatencyReport:
        return self._report

    def measure(
        self, func: Callable[[], None], iterations: int = 1000, warmup: int = 10
    ) -> LatencyReport:
        """Run *func* *iterations* times and record per-call latency."""
        for _ in range(warmup):
            func()
        for _ in range(iterations):
            with self:
                func()
        return self._report


__all__ = ["LatencyReport", "LatencyProfiler"]

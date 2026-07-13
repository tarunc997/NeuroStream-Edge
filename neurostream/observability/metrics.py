"""Metrics — an :class:`~neurostream.runtime.events.Observer` that aggregates counters.

Maintains running counters and gauges derived from runtime events, enabling
throughput, buffer-fill, and inference-rate monitoring without coupling
collection logic into the runtime.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Dict

from ..runtime.events import (
    BUFFER_OVERFLOW,
    BUFFER_WRITE,
    Event,
    INFERENCE_COMPLETED,
    Observer,
    SAMPLE_RECEIVED,
    WINDOW_GENERATED,
)


class Metrics(Observer):
    """Observer that aggregates simple counters and gauges from events.

    Tracks sample counts, window counts, inference counts, buffer overflows,
    and total bytes written. Thread-safe.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = defaultdict(int)
        self._first_ts: float | None = None
        self._last_ts: float | None = None

    def on_event(self, event: Event) -> None:
        with self._lock:
            if self._first_ts is None:
                self._first_ts = event.timestamp
            self._last_ts = event.timestamp

            if event.type == SAMPLE_RECEIVED:
                self._counters["samples_received"] += event.data.get(
                    "n_samples", 1
                )
            elif event.type == BUFFER_WRITE:
                self._counters["buffer_writes"] += event.data.get(
                    "n_samples", 1
                )
            elif event.type == BUFFER_OVERFLOW:
                self._counters["buffer_overflows"] += event.data.get(
                    "n_lost", 1
                )
            elif event.type == WINDOW_GENERATED:
                self._counters["windows_generated"] += 1
            elif event.type == INFERENCE_COMPLETED:
                self._counters["inferences"] += 1

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def counters(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def get(self, name: str, default: int = 0) -> int:
        with self._lock:
            return self._counters.get(name, default)

    @property
    def elapsed(self) -> float:
        """Wall-clock seconds between the first and last observed event."""
        with self._lock:
            if self._first_ts is None or self._last_ts is None:
                return 0.0
            return self._last_ts - self._first_ts

    def throughput(self) -> Dict[str, float]:
        """Return per-second rates for key counters."""
        elapsed = self.elapsed
        if elapsed <= 0:
            return {}
        with self._lock:
            return {
                name: count / elapsed
                for name, count in self._counters.items()
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._first_ts = None
            self._last_ts = None


__all__ = ["Metrics"]

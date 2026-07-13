"""Profiler — an :class:`~neurostream.runtime.events.Observer` that times stages.

Records per-stage wall-clock durations by pairing ``*_started`` and
``*_completed`` events. Useful for latency characterisation without coupling
timing logic into the runtime.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Dict, List

from ..runtime.events import Event, Observer


class Profiler(Observer):
    """Observer that measures durations between start/complete event pairs.

    For a stage ``"inference"``, the profiler pairs
    :data:`~neurostream.runtime.events.INFERENCE_STARTED` with
    :data:`~neurostream.runtime.events.INFERENCE_COMPLETED` and records the
    elapsed time in seconds.

    Parameters
    ----------
    stages:
        Mapping of stage name to a ``(start_event, complete_event)`` tuple.
        Defaults to the standard inference stage.
    """

    DEFAULT_STAGES = {
        "inference": ("inference_started", "inference_completed"),
    }

    def __init__(
        self, stages: Dict[str, tuple] = None
    ) -> None:
        self._stages = dict(stages) if stages else dict(self.DEFAULT_STAGES)
        self._open: Dict[str, float] = {}  # stage -> start timestamp
        self._durations: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def on_event(self, event: Event) -> None:
        with self._lock:
            for stage, (start_type, complete_type) in self._stages.items():
                if event.type == start_type:
                    self._open[stage] = event.timestamp
                elif event.type == complete_type and stage in self._open:
                    elapsed = event.timestamp - self._open.pop(stage)
                    self._durations[stage].append(elapsed)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def durations(self, stage: str) -> List[float]:
        """Return the list of recorded durations (seconds) for *stage*."""
        with self._lock:
            return list(self._durations.get(stage, []))

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Return per-stage statistics: count, mean, min, max, total."""
        import numpy as np

        result: Dict[str, Dict[str, float]] = {}
        with self._lock:
            for stage, times in self._durations.items():
                if not times:
                    continue
                arr = np.asarray(times)
                result[stage] = {
                    "count": float(arr.size),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "total": float(arr.sum()),
                }
        return result

    def reset(self) -> None:
        with self._lock:
            self._open.clear()
            self._durations.clear()


__all__ = ["Profiler"]

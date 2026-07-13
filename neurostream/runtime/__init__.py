"""Runtime layer — orchestration of the online inference pipeline.

The :class:`Runtime` coordinates all subsystems through dependency injection
and implements the Pipeline pattern::

    SignalSource → Buffer → WindowGenerator → InferenceEngine → Prediction

It publishes events to an :class:`EventBus` (Observer pattern) so that
observers (logger, profiler, metrics) consume them independently.

Components
----------
* :class:`Runtime` — the online inference orchestrator.
* :class:`EventBus` / :class:`Event` / :class:`Observer` — event system.
"""

from .events import (
    ALL_EVENTS,
    Event,
    EventBus,
    Observer,
)
from .runtime import Runtime

__all__ = [
    "Runtime",
    "EventBus",
    "Event",
    "Observer",
    "ALL_EVENTS",
]

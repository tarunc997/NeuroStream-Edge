"""Event system implementing the Observer pattern.

The runtime publishes events; observers (logger, profiler, metrics, benchmark)
consume them independently. This decouples instrumentation from execution.

See ``docs/architecture/design_pattern.md`` -> "6. Observer Pattern".
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, DefaultDict, Dict, List, Optional, Union

# ---------------------------------------------------------------------------
# Well-known event type constants
# ---------------------------------------------------------------------------

# Acquisition
SAMPLE_RECEIVED = "sample_received"
SOURCE_STARTED = "source_started"
SOURCE_STOPPED = "source_stopped"

# Streaming
BUFFER_WRITE = "buffer_write"
BUFFER_OVERFLOW = "buffer_overflow"
BUFFER_CLEARED = "buffer_cleared"

# Windowing
WINDOW_GENERATED = "window_generated"

# Inference
INFERENCE_STARTED = "inference_started"
INFERENCE_COMPLETED = "inference_completed"

# Runtime
RUNTIME_STARTED = "runtime_started"
RUNTIME_STOPPED = "runtime_stopped"
RUNTIME_ERROR = "runtime_error"

# Latency
LATENCY_MEASURED = "latency_measured"

ALL_EVENTS = "*"


# ---------------------------------------------------------------------------
# Event dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """An immutable runtime event.

    Attributes
    ----------
    type:
        A string identifier for the event (use the ``*_`` constants above).
    timestamp:
        Monotonic timestamp in seconds (``time.monotonic()``).
    data:
        Arbitrary payload associated with the event.
    """

    type: str
    timestamp: float = field(default_factory=time.monotonic)
    data: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Observer interface
# ---------------------------------------------------------------------------


class Observer(ABC):
    """Interface for any component that reacts to runtime events."""

    @abstractmethod
    def on_event(self, event: Event) -> None:
        """Handle a single event."""
        raise NotImplementedError


# A callable observer is anything with the signature ``(event: Event) -> None``.
ObserverLike = Union[Observer, Callable[[Event], None]]


# ---------------------------------------------------------------------------
# Event bus
# ---------------------------------------------------------------------------


class EventBus:
    """A thread-safe publish/subscribe event bus.

    Observers subscribe to either a specific event type or ``ALL_EVENTS``
    to receive every event. Publishing is synchronous; observers are notified
    in subscription order. Exceptions raised by an observer are captured and
    do not interrupt other observers.
    """

    def __init__(self) -> None:
        self._subscribers: DefaultDict[str, List[ObserverLike]] = DefaultDict(list)
        self._lock = threading.RLock()

    # -- subscription -------------------------------------------------------

    def subscribe(self, event_type: str, observer: ObserverLike) -> None:
        """Register *observer* to receive events of *event_type*."""
        with self._lock:
            self._subscribers[event_type].append(observer)

    def unsubscribe(self, event_type: str, observer: ObserverLike) -> None:
        """Remove a previously registered observer."""
        with self._lock:
            if event_type in self._subscribers:
                try:
                    self._subscribers[event_type].remove(observer)
                except ValueError:
                    pass

    # -- publishing ---------------------------------------------------------

    def publish(self, event: Event) -> None:
        """Notify all matching subscribers about *event*."""
        with self._lock:
            targets: List[ObserverLike] = []
            targets.extend(self._subscribers.get(event.type, []))
            targets.extend(self._subscribers.get(ALL_EVENTS, []))

        for observer in targets:
            try:
                if isinstance(observer, Observer):
                    observer.on_event(event)
                else:
                    observer(event)
            except Exception:  # noqa: BLE001 - never let an observer break the bus
                # Keep the runtime alive, but make the failure observable.
                logging.getLogger("neurostream").debug(
                    "Observer %r raised while handling event %r",
                    observer,
                    event.type,
                    exc_info=True,
                )

    # -- convenience --------------------------------------------------------

    def emit(self, event_type: str, **data: Any) -> Event:
        """Create and publish an event in one call. Returns the event."""
        event = Event(type=event_type, data=dict(data))
        self.publish(event)
        return event

    def clear(self) -> None:
        """Remove all subscribers."""
        with self._lock:
            self._subscribers.clear()


__all__ = [
    "Event",
    "Observer",
    "ObserverLike",
    "EventBus",
    "ALL_EVENTS",
    "SAMPLE_RECEIVED",
    "SOURCE_STARTED",
    "SOURCE_STOPPED",
    "BUFFER_WRITE",
    "BUFFER_OVERFLOW",
    "BUFFER_CLEARED",
    "WINDOW_GENERATED",
    "INFERENCE_STARTED",
    "INFERENCE_COMPLETED",
    "RUNTIME_STARTED",
    "RUNTIME_STOPPED",
    "RUNTIME_ERROR",
    "LATENCY_MEASURED",
]

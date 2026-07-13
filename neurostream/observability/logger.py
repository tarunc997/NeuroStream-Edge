"""Logger — an :class:`~neurostream.runtime.events.Observer` that records events.

Decouples logging from runtime execution (Observer pattern). The logger can
write to any Python ``logging.Logger`` or a callable sink.
"""

from __future__ import annotations

import logging
from typing import Callable, Iterable, Optional, Union

from ..runtime.events import Event, Observer

Sink = Union[logging.Logger, Callable[[str], None]]


class Logger(Observer):
    """Observer that formats and forwards runtime events to a logging sink.

    Parameters
    ----------
    sink:
        A :class:`logging.Logger` or a callable accepting a formatted message
        string. Defaults to a module-level logger named ``"neurostream"``.
    level:
        Logging level for event messages (default :data:`logging.INFO`).
    event_types:
        Optional iterable of event types to log. If ``None``, all events are
        logged.
    """

    def __init__(
        self,
        sink: Optional[Sink] = None,
        level: int = logging.INFO,
        event_types: Optional[Iterable[str]] = None,
    ) -> None:
        self._sink: Sink = sink if sink is not None else logging.getLogger(
            "neurostream"
        )
        self._level = level
        self._types = set(event_types) if event_types is not None else None

    def on_event(self, event: Event) -> None:
        if self._types is not None and event.type not in self._types:
            return
        msg = self._format(event)
        if isinstance(self._sink, logging.Logger):
            self._sink.log(self._level, msg)
        else:
            self._sink(msg)

    @staticmethod
    def _format(event: Event) -> str:
        parts = [f"[{event.type}]"]
        if event.data:
            kv = ", ".join(f"{k}={v}" for k, v in sorted(event.data.items()))
            parts.append(kv)
        return " ".join(parts)


__all__ = ["Logger"]

"""Online inference runtime — the orchestration core.

The :class:`Runtime` coordinates all subsystems through dependency injection.
It never instantiates its own dependencies — every component is provided
externally, satisfying the project's core principle:

> **The runtime coordinates components. Components should not depend on each other.**

Pipeline (Pipeline pattern)::

    SignalSource → Buffer → WindowGenerator → InferenceEngine → Prediction

Events are published to an :class:`~neurostream.runtime.events.EventBus`
(Observer pattern) so observers (logger, profiler, metrics) consume them
independently.

See ``docs/architecture/design_pattern.md`` -> "1. Pipeline Pattern",
"3. Dependency Injection", "6. Observer Pattern".
"""

from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

import numpy as np

from ..acquisition.base import SignalSource
from ..models.base import InferenceEngine
from ..storage.base import StorageBackend
from ..streaming.base import Buffer
from ..windowing.base import WindowGenerator
from .events import (
    BUFFER_OVERFLOW,
    BUFFER_WRITE,
    EventBus,
    INFERENCE_COMPLETED,
    INFERENCE_STARTED,
    RUNTIME_ERROR,
    RUNTIME_STARTED,
    RUNTIME_STOPPED,
    SAMPLE_RECEIVED,
    WINDOW_GENERATED,
)

# Type alias for a prediction callback.
PredictionCallback = Callable[[np.ndarray], None]


class Runtime:
    """Online inference runtime that orchestrates a biosignal pipeline.

    All dependencies are injected — the runtime owns no concrete component.

    Parameters
    ----------
    source:
        The :class:`SignalSource` providing continuous samples.
    buffer:
        The :class:`Buffer` absorbing the sample stream.
    window:
        The :class:`WindowGenerator` producing inference-ready windows.
    inference:
        The :class:`InferenceEngine` producing predictions.
    storage:
        Optional :class:`StorageBackend` for recording raw data (offline use).
    event_bus:
        Optional :class:`EventBus`. A fresh one is created if omitted.
    read_chunk:
        Number of samples to pull from the source per acquisition tick.
    idle_sleep:
        Seconds to sleep when no new window is ready (avoids busy-spinning).

    Examples
    --------
    >>> source = SimulatedSignalSource(sample_rate=250, n_channels=8)
    >>> buffer = RingBuffer(capacity=2500, n_channels=8)
    >>> window = SlidingWindowGenerator(buffer, window_size=250, stride=50)
    >>> engine = DummyInferenceEngine(n_outputs=3)
    >>> runtime = Runtime(source, buffer, window, engine)
    >>> runtime.start()        # runs acquisition in a background thread
    >>> runtime.stop()
    """

    def __init__(
        self,
        source: SignalSource,
        buffer: Buffer,
        window: WindowGenerator,
        inference: InferenceEngine,
        storage: Optional[StorageBackend] = None,
        event_bus: Optional[EventBus] = None,
        read_chunk: int = 1,
        idle_sleep: float = 0.001,
    ) -> None:
        self._source = source
        self._buffer = buffer
        self._window = window
        self._inference = inference
        self._storage = storage
        self._events = event_bus or EventBus()
        self._read_chunk = int(read_chunk)
        self._idle_sleep = float(idle_sleep)

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._lock = threading.RLock()

        self._predictions: List[np.ndarray] = []
        self._on_prediction: Optional[PredictionCallback] = None

    # ------------------------------------------------------------------
    # Dependency-injection accessors
    # ------------------------------------------------------------------

    @property
    def source(self) -> SignalSource:
        return self._source

    @property
    def buffer(self) -> Buffer:
        return self._buffer

    @property
    def window(self) -> WindowGenerator:
        return self._window

    @property
    def inference(self) -> InferenceEngine:
        return self._inference

    @property
    def storage(self) -> Optional[StorageBackend]:
        return self._storage

    @property
    def events(self) -> EventBus:
        return self._events

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def predictions(self) -> List[np.ndarray]:
        """List of predictions produced so far (thread-safe copy)."""
        with self._lock:
            return list(self._predictions)

    def on_prediction(self, callback: PredictionCallback) -> None:
        """Register a callback invoked with each new prediction."""
        self._on_prediction = callback

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start acquisition + inference in a background thread."""
        with self._lock:
            if self._running:
                return
            self._stop_event.clear()
            self._source.start()
            self._running = True
            self._events.emit(RUNTIME_STARTED)
            self._thread = threading.Thread(
                target=self._run_loop, name="neurostream-runtime", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        """Signal the runtime to stop and wait for the background thread."""
        with self._lock:
            if not self._running:
                return
            self._stop_event.set()
            self._running = False

        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

        try:
            self._source.stop()
        except Exception:  # noqa: BLE001
            pass
        if self._storage is not None:
            try:
                self._storage.flush()
            except Exception:  # noqa: BLE001
                pass
        self._events.emit(RUNTIME_STOPPED)

    def run_for(self, duration: float) -> List[np.ndarray]:
        """Run the pipeline for *duration* seconds, then stop.

        Convenience method for batch/example usage. Returns the list of
        predictions produced.
        """
        self.start()
        try:
            self._stop_event.wait(duration)
        finally:
            self.stop()
        return self.predictions

    # ------------------------------------------------------------------
    # Main loop (Pipeline pattern)
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001
                self._events.emit(RUNTIME_ERROR, error=str(exc))
                # Brief back-off to avoid a tight error loop.
                self._stop_event.wait(self._idle_sleep)

    def _tick(self) -> None:
        # 1. Acquisition: pull samples from the source.
        data = self._source.read(self._read_chunk)
        if data is not None and data.size > 0:
            self._events.emit(SAMPLE_RECEIVED, n_samples=data.shape[0])

            # 2. Storage (optional, offline recording).
            if self._storage is not None:
                self._storage.write(data)

            # 3. Streaming: write into the buffer.
            was_full = self._buffer.is_full
            written = self._buffer.write(data)
            self._events.emit(BUFFER_WRITE, n_samples=written)
            if written < data.shape[0]:
                # A single batch exceeded capacity; only part was kept.
                self._events.emit(
                    BUFFER_OVERFLOW, n_lost=data.shape[0] - written
                )
            elif was_full and written > 0:
                # Buffer was already full: this write silently overwrote
                # ``written`` of the oldest samples.
                self._events.emit(BUFFER_OVERFLOW, n_overwritten=written)

        # 4. Windowing: check for a ready window.
        window = self._window.next()
        if window is None:
            self._stop_event.wait(self._idle_sleep)
            return

        self._events.emit(
            WINDOW_GENERATED,
            window_size=window.shape[0],
            n_channels=window.shape[1],
        )

        # 5. Inference: produce a prediction.
        self._events.emit(INFERENCE_STARTED)
        t0 = time.monotonic()
        prediction = self._inference.predict(window)
        latency = time.monotonic() - t0
        self._events.emit(
            INFERENCE_COMPLETED, latency=latency, shape=list(prediction.shape)
        )

        with self._lock:
            self._predictions.append(prediction)
        if self._on_prediction is not None:
            try:
                self._on_prediction(prediction)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "Runtime":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


__all__ = ["Runtime", "PredictionCallback"]

"""Lab Streaming Layer (LSL) adapter.

Wraps `pylsl <https://github.com/labstreaminglayer/liblsl-Python>`_ so an LSL
inlet can be used as a :class:`~neurostream.acquisition.base.SignalSource`.
``pylsl`` is imported lazily.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..base import SignalSource


class LSLAdapter(SignalSource):
    """Adapter that exposes an LSL inlet as a :class:`SignalSource`.

    Parameters
    ----------
    stream_name:
        Name of the LSL stream to resolve (``None`` resolves any stream).
    stream_type:
        Type of the LSL stream to resolve (e.g. ``"EEG"``).
    sample_rate:
        Nominal sampling rate in Hz (metadata).

    Notes
    -----
    Requires the optional ``pylsl`` dependency::

        pip install neurostream-edge[lsl]
    """

    def __init__(
        self,
        stream_name: Optional[str] = None,
        stream_type: Optional[str] = None,
        sample_rate: float = 250.0,
    ) -> None:
        self._stream_name = stream_name
        self._stream_type = stream_type
        self._sample_rate = float(sample_rate)
        self._inlet: Any = None
        self._n_channels = 1
        self._running = False

    # ------------------------------------------------------------------
    # Lazy import
    # ------------------------------------------------------------------

    def _import_lsl(self) -> Any:
        try:
            from pylsl import (  # type: ignore[import-not-found]
                StreamInlet,
                resolve_byprop,
                resolve_stream,
            )
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "pylsl is not installed. Install it with "
                "'pip install neurostream-edge[lsl]'."
            ) from exc
        return StreamInlet, resolve_byprop, resolve_stream

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:  # pragma: no cover - requires LSL network
        StreamInlet, resolve_byprop, resolve_stream = self._import_lsl()
        if self._stream_name is not None:
            streams = resolve_byprop("name", self._stream_name, timeout=2.0)
        elif self._stream_type is not None:
            streams = resolve_byprop("type", self._stream_type, timeout=2.0)
        else:
            streams = resolve_stream()
        if not streams:
            raise RuntimeError("No LSL stream found.")
        self._inlet = StreamInlet(streams[0])
        info = self._inlet.info()
        self._n_channels = info.channel_count()
        self._sample_rate = info.nominal_srate()
        self._running = True

    def stop(self) -> None:  # pragma: no cover - requires LSL network
        if self._inlet is not None:
            self._inlet.close_stream()
            self._inlet = None
        self._running = False

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def read(self, n_samples: Optional[int] = None) -> np.ndarray:  # pragma: no cover
        if self._inlet is None:
            raise RuntimeError("Source is not started.")
        max_samples = int(n_samples) if n_samples is not None else 1
        samples, _ = self._inlet.pull_chunk(max_samples=max_samples)
        if not samples:
            return np.empty((0, self._n_channels), dtype=np.float32)
        return np.asarray(samples, dtype=np.float32)


__all__ = ["LSLAdapter"]

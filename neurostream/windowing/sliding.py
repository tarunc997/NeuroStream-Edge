"""Sliding-window generator.

Extracts overlapping fixed-size windows from a :class:`~neurostream.streaming.base.Buffer`.
This is the standard windowing strategy for online inference: every *stride*
new samples, a fresh window of *window_size* samples is emitted.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..streaming.base import Buffer
from .base import WindowGenerator


class SlidingWindowGenerator(WindowGenerator):
    """Generate overlapping windows from a streaming buffer.

    Parameters
    ----------
    buffer:
        The source :class:`Buffer` to read windows from.
    window_size:
        Number of samples per window.
    stride:
        Number of *new* samples required before emitting the next window.
        Must be ``>= 1``. When ``stride < window_size`` windows overlap.

    Notes
    -----
    The generator peeks at the *latest* ``window_size`` samples without
    consuming them, then tracks how many new samples have arrived since the
    last emitted window. A window is emitted once at least ``stride`` new
    samples are available.

    New-data detection uses the buffer's monotonic ``total_written`` counter
    (not ``size``, which saturates at capacity), so emission continues
    correctly even after the buffer fills and begins overwriting its oldest
    samples.
    """

    def __init__(self, buffer: Buffer, window_size: int, stride: int) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        if window_size > buffer.capacity:
            raise ValueError(
                f"window_size ({window_size}) exceeds buffer capacity "
                f"({buffer.capacity})."
            )

        self._buffer = buffer
        self._window_size = int(window_size)
        self._stride = int(stride)
        self._last_emitted_total = 0
        self._primed = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def stride(self) -> int:
        return self._stride

    @property
    def n_channels(self) -> int:
        return self._buffer.n_channels

    # ------------------------------------------------------------------
    # Window generation
    # ------------------------------------------------------------------

    def next(self) -> Optional[np.ndarray]:
        # ``total_written`` is monotonic and never saturates at capacity, so it
        # reliably detects new data even once the buffer is full and
        # overwriting its oldest samples.
        total = self._buffer.total_written

        # Prime: wait until the buffer holds at least one full window.
        if not self._primed:
            if self._buffer.size < self._window_size:
                return None
            self._primed = True
            self._last_emitted_total = total
            return self._buffer.latest(self._window_size)

        # Emit when enough new samples have accumulated.
        if total - self._last_emitted_total >= self._stride:
            self._last_emitted_total = total
            return self._buffer.latest(self._window_size)

        return None

    def reset(self) -> None:
        self._primed = False
        self._last_emitted_total = 0


__all__ = ["SlidingWindowGenerator"]

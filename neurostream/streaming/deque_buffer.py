"""Deque-based buffer implementation.

Uses :class:`collections.deque` with a ``maxlen`` to provide fixed-capacity
storage. Simpler than the ring buffer but with slightly higher per-sample
overhead due to Python-object boxing. Useful as a reference implementation
and for correctness cross-checking.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Optional

import numpy as np

from .base import Buffer


class DequeBuffer(Buffer):
    """A fixed-capacity buffer backed by :class:`collections.deque`.

    Parameters
    ----------
    capacity:
        Maximum number of samples.
    n_channels:
        Number of channels per sample.
    dtype:
        Storage dtype (default ``float32``).
    """

    def __init__(
        self,
        capacity: int,
        n_channels: int,
        dtype: np.dtype = np.float32,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")

        self._capacity = int(capacity)
        self._n_channels = int(n_channels)
        self._dtype = np.dtype(dtype)
        self._dq: deque = deque(maxlen=self._capacity)
        self._total_written = 0
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._dq)

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total_written

    def write(self, data: np.ndarray) -> int:
        arr = self._validate_input(data)
        with self._lock:
            for row in arr:
                self._dq.append(row)
            self._total_written += arr.shape[0]
            return arr.shape[0]

    def read(self, n: Optional[int] = None) -> np.ndarray:
        with self._lock:
            if n is None:
                n = len(self._dq)
            else:
                n = min(int(n), len(self._dq))
            if n == 0:
                return np.empty((0, self._n_channels), dtype=self._dtype)
            out = np.array(
                [self._dq.popleft() for _ in range(n)], dtype=self._dtype
            )
            return out

    def latest(self, n: int) -> np.ndarray:
        with self._lock:
            n = min(int(n), len(self._dq))
            if n <= 0:
                return np.empty((0, self._n_channels), dtype=self._dtype)
            items = list(self._dq)[-n:]
            return np.array(items, dtype=self._dtype)

    def clear(self) -> None:
        with self._lock:
            self._dq.clear()


__all__ = ["DequeBuffer"]

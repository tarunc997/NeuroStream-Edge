"""Ring buffer — the primary streaming buffer implementation.

A ring (circular) buffer pre-allocates a fixed block of memory and reuses it
by wrapping an index around the end of the array. This gives O(1) writes and
reads with zero per-sample allocation, making it ideal for low-latency,
fixed-memory biosignal streaming.

This is the central data structure of the current development milestone.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from .base import Buffer


class RingBuffer(Buffer):
    """A thread-safe, fixed-capacity circular buffer backed by a NumPy array.

    Parameters
    ----------
    capacity:
        Maximum number of samples the buffer can hold.
    n_channels:
        Number of channels per sample.
    dtype:
        NumPy dtype for the underlying storage (default ``float32``).

    Notes
    -----
    * Memory is allocated exactly once at construction time.
    * When the buffer is full, new writes overwrite the oldest samples.
    * All public methods are protected by a re-entrant lock so the buffer can
      be shared between an acquisition thread and a consumer thread.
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

        # Pre-allocated fixed storage — never resized.
        self._buf: np.ndarray = np.zeros(
            (self._capacity, self._n_channels), dtype=self._dtype
        )

        # ``_head`` points to the index where the *next* sample will be written.
        # ``_size`` tracks how many valid samples are stored.
        # ``_total_written`` is a monotonic counter that never saturates; it is
        # used by window generators to detect *new* data after the buffer is full.
        self._head = 0
        self._size = 0
        self._total_written = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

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
            return self._size

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total_written

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def write(self, data: np.ndarray) -> int:
        """Write samples, overwriting the oldest data when full.

        Returns the number of samples written (always equals the input length
        because overflow silently discards the oldest samples).
        """
        arr = self._validate_input(data)
        n = arr.shape[0]

        with self._lock:
            # If the incoming batch is larger than capacity, keep only the
            # most-recent ``capacity`` samples.
            if n > self._capacity:
                arr = arr[-self._capacity :]
                n = self._capacity

            end = self._head + n
            if end <= self._capacity:
                # Fast path: contiguous write, no wrap-around.
                self._buf[self._head : end] = arr
            else:
                # Slow path: the write wraps around the end of the array.
                first = self._capacity - self._head
                self._buf[self._head :] = arr[:first]
                wrap = n - first
                self._buf[:wrap] = arr[first:]

            self._head = (self._head + n) % self._capacity
            self._size = min(self._size + n, self._capacity)
            self._total_written += n
            return n

    def read(self, n: Optional[int] = None) -> np.ndarray:
        """Remove and return the *n* oldest samples (FIFO order)."""
        with self._lock:
            if n is None:
                n = self._size
            else:
                n = min(int(n), self._size)

            if n == 0:
                return np.empty((0, self._n_channels), dtype=self._dtype)

            # The oldest sample sits ``_size`` slots behind ``_head``.
            start = (self._head - self._size) % self._capacity
            end = start + n

            if end <= self._capacity:
                result = self._buf[start:end].copy()
            else:
                first = self._capacity - start
                result = np.concatenate(
                    [self._buf[start:], self._buf[: n - first]], axis=0
                )

            self._size -= n
            return result

    def latest(self, n: int) -> np.ndarray:
        """Return the *n* newest samples without removing them."""
        with self._lock:
            n = min(int(n), self._size)
            if n <= 0:
                return np.empty((0, self._n_channels), dtype=self._dtype)

            start = (self._head - n) % self._capacity
            end = start + n

            if end <= self._capacity:
                return self._buf[start:end].copy()
            first = self._capacity - start
            return np.concatenate(
                [self._buf[start:], self._buf[: n - first]], axis=0
            )

    def clear(self) -> None:
        with self._lock:
            self._head = 0
            self._size = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def snapshot(self) -> np.ndarray:
        """Return a copy of all valid samples in chronological order."""
        return self.read()  # type: ignore[return-value]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{type(self).__name__}(capacity={self._capacity}, "
            f"n_channels={self._n_channels}, dtype={self._dtype}, "
            f"size={self.size})"
        )


__all__ = ["RingBuffer"]

"""Shared-memory buffer implementation.

Uses :mod:`multiprocessing.shared_memory` to back the buffer, allowing it to
be shared across processes. This is useful for architectures where acquisition
and inference run in separate processes.

Requires Python 3.8+ (``shared_memory`` is part of the standard library).
"""

from __future__ import annotations

import threading
from multiprocessing import shared_memory
from typing import Any, Optional

import numpy as np

from .base import Buffer


class SharedMemoryBuffer(Buffer):
    """A fixed-capacity ring buffer backed by a shared-memory block.

    Parameters
    ----------
    capacity:
        Maximum number of samples.
    n_channels:
        Number of channels per sample.
    dtype:
        Storage dtype (default ``float32``).
    name:
        Optional name of an existing shared-memory block to attach to. When
        omitted a new, uniquely-named block is created.
    lock:
        Optional lock used to serialise access. Defaults to a
        :class:`threading.RLock`, which only synchronises threads *within a
        single process*. For genuine cross-process safety, pass a shared
        :class:`multiprocessing.Lock` / :class:`multiprocessing.RLock` to
        every process that attaches to the same block.

    Notes
    -----
    Call :meth:`close` when finished, and :meth:`unlink` on the owning
    process to release the underlying OS resource.

    .. warning::

        The default lock is **not** shared across processes. Concurrent
        access from independent processes requires an externally-supplied
        cross-process *lock*.
    """

    def __init__(
        self,
        capacity: int,
        n_channels: int,
        dtype: np.dtype = np.float32,
        name: Optional[str] = None,
        lock: Optional[Any] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")

        self._capacity = int(capacity)
        self._n_channels = int(n_channels)
        self._dtype = np.dtype(dtype)

        shape = (self._capacity, self._n_channels)
        nbytes = int(np.prod(shape)) * self._dtype.itemsize

        # Metadata: we store head, size and total_written (each int64) at the
        # start of the shared block, followed by the sample data.
        meta_nbytes = 3 * np.dtype(np.int64).itemsize
        total_nbytes = nbytes + meta_nbytes

        if name is None:
            self._shm = shared_memory.SharedMemory(create=True, size=total_nbytes)
            self._owns = True
        else:
            self._shm = shared_memory.SharedMemory(name=name)
            self._owns = False

        # View the metadata region as three int64 values.
        self._meta = np.ndarray(
            (3,), dtype=np.int64, buffer=self._shm.buf[:meta_nbytes]
        )
        # View the data region as the sample array.
        self._buf = np.ndarray(
            shape, dtype=self._dtype, buffer=self._shm.buf[meta_nbytes:]
        )

        if self._owns:
            self._meta[0] = 0  # head
            self._meta[1] = 0  # size
            self._meta[2] = 0  # total_written

        self._lock = lock if lock is not None else threading.RLock()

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
    def name(self) -> str:
        return self._shm.name

    @property
    def size(self) -> int:
        with self._lock:
            return int(self._meta[1])

    @property
    def total_written(self) -> int:
        with self._lock:
            return int(self._meta[2])

    @property
    def _head(self) -> int:
        return int(self._meta[0])

    @_head.setter
    def _head(self, value: int) -> None:
        self._meta[0] = value % self._capacity

    @property
    def _sz(self) -> int:
        return int(self._meta[1])

    @_sz.setter
    def _sz(self, value: int) -> None:
        self._meta[1] = min(int(value), self._capacity)

    @property
    def _total(self) -> int:
        return int(self._meta[2])

    @_total.setter
    def _total(self, value: int) -> None:
        self._meta[2] = int(value)

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def write(self, data: np.ndarray) -> int:
        arr = self._validate_input(data)
        n = arr.shape[0]
        with self._lock:
            if n > self._capacity:
                arr = arr[-self._capacity :]
                n = self._capacity

            head = self._head
            end = head + n
            if end <= self._capacity:
                self._buf[head:end] = arr
            else:
                first = self._capacity - head
                self._buf[head:] = arr[:first]
                wrap = n - first
                self._buf[:wrap] = arr[first:]

            self._head = head + n
            self._sz = self._sz + n
            self._total = self._total + n
            return n

    def read(self, n: Optional[int] = None) -> np.ndarray:
        with self._lock:
            sz = self._sz
            if n is None:
                n = sz
            else:
                n = min(int(n), sz)
            if n == 0:
                return np.empty((0, self._n_channels), dtype=self._dtype)

            head = self._head
            start = (head - sz) % self._capacity
            end = start + n
            if end <= self._capacity:
                result = self._buf[start:end].copy()
            else:
                first = self._capacity - start
                result = np.concatenate(
                    [self._buf[start:], self._buf[: n - first]], axis=0
                )
            self._sz = sz - n
            return result

    def latest(self, n: int) -> np.ndarray:
        with self._lock:
            sz = self._sz
            n = min(int(n), sz)
            if n <= 0:
                return np.empty((0, self._n_channels), dtype=self._dtype)
            head = self._head
            start = (head - n) % self._capacity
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
            self._sz = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the local handle to the shared-memory block."""
        try:
            self._shm.close()
        except Exception:  # noqa: BLE001
            pass

    def unlink(self) -> None:
        """Free the shared-memory block (call only on the owning process)."""
        if self._owns:
            try:
                self._shm.unlink()
            except Exception:  # noqa: BLE001
                pass

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["SharedMemoryBuffer"]

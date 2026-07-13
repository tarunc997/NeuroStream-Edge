"""Raw binary file storage backend.

A simple append-only backend that writes sample data directly to a binary
file using a fixed ``np.dtype``. Lighter-weight than the memmap backend but
without random-access growth management — it just appends bytes.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .base import StorageBackend


class BinaryStorage(StorageBackend):
    """Append-only storage backed by a raw binary file.

    Parameters
    ----------
    path:
        Path to the binary data file.
    n_channels:
        Number of channels per sample.
    dtype:
        Storage dtype (default ``float32``).
    mode:
        ``"ab"`` to append (default) or ``"wb"`` to truncate/create.
    """

    def __init__(
        self,
        path: str,
        n_channels: int,
        dtype: np.dtype = np.float32,
        mode: str = "ab",
    ) -> None:
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")

        self._path = str(path)
        self._n_channels = int(n_channels)
        self._dtype = np.dtype(dtype)
        self._mode = mode
        self._fh = open(self._path, mode)
        self._count = self._existing_count()

    def _existing_count(self) -> int:
        """Count samples already in the file (for append mode)."""
        try:
            nbytes = os.path.getsize(self._path)
        except OSError:
            return 0
        per_sample = self._n_channels * self._dtype.itemsize
        return nbytes // per_sample if per_sample else 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def n_samples(self) -> int:
        return self._count

    @property
    def path(self) -> str:
        return self._path

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def write(self, data: np.ndarray) -> int:
        arr = np.asarray(data, dtype=self._dtype)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self._n_channels:
            raise ValueError(
                f"Expected (*, {self._n_channels}) array, got {arr.shape}."
            )
        n = arr.shape[0]
        self._fh.write(arr.tobytes())
        self._count += n
        return n

    def read(self, start: int = 0, stop: Optional[int] = None) -> np.ndarray:
        if stop is None:
            stop = self._count
        start = max(0, start)
        stop = min(stop, self._count)
        if start >= stop:
            return np.empty((0, self._n_channels), dtype=self._dtype)

        per_sample = self._n_channels * self._dtype.itemsize
        offset = start * per_sample
        count = stop - start

        # Flush pending writes so on-disk content is current.
        self._fh.flush()

        # Read from disk without disturbing the write handle.
        arr = np.fromfile(
            self._path, dtype=self._dtype, count=count * self._n_channels,
            offset=offset,
        )
        return arr.reshape(count, self._n_channels)

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["BinaryStorage"]

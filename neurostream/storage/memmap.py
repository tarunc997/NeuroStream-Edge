"""NumPy memory-mapped storage backend.

Uses :func:`numpy.memmap` to store a growable array of biosignal samples on
disk. Memory-mapping allows datasets larger than RAM to be read efficiently
with random access, which is ideal for offline window generation and training.
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from .base import StorageBackend


class MemmapStorage(StorageBackend):
    """Append-only storage backed by a NumPy memory-mapped file.

    The data file grows as samples are written. A companion ``.meta.json``
    file records the shape, dtype, and sample count so the dataset can be
    reopened later.

    Parameters
    ----------
    path:
        Path to the ``.npy`` / raw data file.
    n_channels:
        Number of channels per sample.
    dtype:
        Storage dtype (default ``float32``).
    mode:
        ``"r+"`` to open an existing file for appending, or ``"w+"`` to create
        a new file (default). When opening an existing file the metadata is
        loaded automatically.
    growth_factor:
        When the file needs to expand, it is reallocated to
        ``current_capacity * growth_factor`` (default 1.5). This amortises
        reallocation cost.
    """

    META_SUFFIX = ".meta.json"

    def __init__(
        self,
        path: str,
        n_channels: int,
        dtype: np.dtype = np.float32,
        mode: str = "w+",
        growth_factor: float = 1.5,
    ) -> None:
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")
        if growth_factor < 1.0:
            raise ValueError("growth_factor must be >= 1.0")

        self._path = str(path)
        self._n_channels = int(n_channels)
        self._dtype = np.dtype(dtype)
        self._growth_factor = float(growth_factor)
        self._meta_path = self._path + self.META_SUFFIX

        self._count = 0  # number of valid samples written
        self._capacity = 0  # allocated rows in the memmap

        if mode.startswith("r") and os.path.exists(self._meta_path):
            self._load_meta()
            self._mmap = np.memmap(
                self._path,
                dtype=self._dtype,
                mode="r+" if mode == "r+" else "r",
                shape=(self._capacity, self._n_channels),
            )
        else:
            # Start with a small initial capacity.
            self._capacity = 1024
            self._count = 0
            self._mmap = np.memmap(
                self._path,
                dtype=self._dtype,
                mode="w+",
                shape=(self._capacity, self._n_channels),
            )
            self._save_meta()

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
    # Metadata persistence
    # ------------------------------------------------------------------

    def _save_meta(self) -> None:
        meta = {
            "n_channels": self._n_channels,
            "dtype": str(self._dtype),
            "count": self._count,
            "capacity": self._capacity,
        }
        with open(self._meta_path, "w") as fh:
            json.dump(meta, fh)

    def _load_meta(self) -> None:
        with open(self._meta_path) as fh:
            meta = json.load(fh)
        self._n_channels = int(meta["n_channels"])
        self._dtype = np.dtype(meta["dtype"])
        self._count = int(meta["count"])
        self._capacity = int(meta["capacity"])

    # ------------------------------------------------------------------
    # Internal growth
    # ------------------------------------------------------------------

    def _ensure_capacity(self, needed: int) -> None:
        if self._count + needed <= self._capacity:
            return

        new_capacity = max(
            self._capacity + 1,
            int(self._capacity * self._growth_factor),
            self._count + needed,
        )
        # Flush current data, then recreate the memmap with the new size.
        self._mmap.flush()
        old = np.array(self._mmap[: self._count])
        self._mmap = np.memmap(
            self._path,
            dtype=self._dtype,
            mode="w+",
            shape=(new_capacity, self._n_channels),
        )
        self._mmap[: self._count] = old
        self._capacity = new_capacity
        self._save_meta()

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
        self._ensure_capacity(n)
        self._mmap[self._count : self._count + n] = arr
        self._count += n
        # Metadata is persisted on flush()/close() rather than on every write
        # to avoid per-batch disk I/O in the hot path.
        return n

    def read(self, start: int = 0, stop: Optional[int] = None) -> np.ndarray:
        if stop is None:
            stop = self._count
        start = max(0, start)
        stop = min(stop, self._count)
        if start >= stop:
            return np.empty((0, self._n_channels), dtype=self._dtype)
        return np.array(self._mmap[start:stop])

    def flush(self) -> None:
        self._mmap.flush()
        self._save_meta()

    def close(self) -> None:
        try:
            self.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            del self._mmap
        except Exception:  # noqa: BLE001
            pass

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["MemmapStorage"]

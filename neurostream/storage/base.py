"""Storage backend interface for the storage layer.

Defines the abstract :class:`StorageBackend` contract. Storage is intentionally
separated from the online inference runtime — it belongs to the offline data
pipeline. The runtime can optionally record raw data, but never depends on a
specific storage format.

See ``docs/architecture/design_pattern.md`` -> "Storage Independent".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class StorageBackend(ABC):
    """Abstract base class for biosignal storage backends.

    A storage backend appends continuous sample streams to persistent storage
    and supports random/sequential reads for offline dataset generation.

    Implementations must be **storage-format independent** from the caller's
    perspective — only the interface matters.
    """

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Number of channels stored per sample."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """Storage dtype."""
        raise NotImplementedError

    @property
    @abstractmethod
    def n_samples(self) -> int:
        """Total number of samples currently stored."""
        raise NotImplementedError

    @abstractmethod
    def write(self, data: np.ndarray) -> int:
        """Append *data* (shape ``(n_samples, n_channels)``) to storage.

        Returns the number of samples written.
        """
        raise NotImplementedError

    @abstractmethod
    def read(
        self, start: int = 0, stop: Optional[int] = None
    ) -> np.ndarray:
        """Read samples in the half-open range ``[start, stop)``."""
        raise NotImplementedError

    @abstractmethod
    def flush(self) -> None:
        """Flush any buffered data to the underlying medium."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close the backend and release resources."""
        raise NotImplementedError

    # Context-manager support
    def __enter__(self) -> "StorageBackend":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __len__(self) -> int:
        return self.n_samples


__all__ = ["StorageBackend"]

"""Buffer interface for the streaming layer.

Defines the abstract :class:`Buffer` contract that every streaming buffer
implementation must satisfy. The runtime depends only on this interface,
allowing different strategies (ring, deque, shared-memory) to be swapped
without affecting the rest of the pipeline.

See ``docs/architecture/design_pattern.md`` -> "2. Strategy Pattern".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class Buffer(ABC):
    """Abstract base class for fixed-capacity streaming buffers.

    A buffer stores a continuous, time-ordered sequence of multi-channel
    samples. Each sample is a 1-D array of shape ``(n_channels,)`` and the
    buffer exposes contiguous chunks of shape ``(n_samples, n_channels)``.

    Implementations must be **fixed-memory**: once allocated, the underlying
    storage should not grow. When the buffer is full, the oldest samples are
    overwritten (circular semantics).
    """

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def capacity(self) -> int:
        """Maximum number of samples the buffer can hold."""
        raise NotImplementedError

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Number of channels per sample."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """Numeric dtype of the stored samples."""
        raise NotImplementedError

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of samples currently stored."""
        raise NotImplementedError

    @property
    @abstractmethod
    def total_written(self) -> int:
        """Total number of samples ever written.

        This is a **monotonic** counter: it never decreases and never
        saturates at ``capacity``. It is the correct signal for detecting
        *new* data even when the buffer is full and overwriting old samples
        (unlike :attr:`size`, which saturates at :attr:`capacity`).
        """
        raise NotImplementedError

    @property
    def is_empty(self) -> bool:
        """``True`` when no samples are stored."""
        return self.size == 0

    @property
    def is_full(self) -> bool:
        """``True`` when the buffer holds its maximum number of samples."""
        return self.size >= self.capacity

    @property
    def available(self) -> int:
        """Number of free slots."""
        return self.capacity - self.size

    def __len__(self) -> int:
        return self.size

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    @abstractmethod
    def write(self, data: np.ndarray) -> int:
        """Append *data* to the buffer.

        Parameters
        ----------
        data:
            Array of shape ``(n_samples, n_channels)`` (or a single sample of
            shape ``(n_channels,)``).

        Returns
        -------
        int
            The number of samples actually written (may be fewer than
            requested if *data* exceeds the buffer capacity in a single call
            for non-overwriting semantics).
        """
        raise NotImplementedError

    @abstractmethod
    def read(self, n: Optional[int] = None) -> np.ndarray:
        """Read and *remove* up to *n* samples from the front of the buffer.

        If *n* is ``None``, all available samples are read.
        """
        raise NotImplementedError

    @abstractmethod
    def latest(self, n: int) -> np.ndarray:
        """Return the *n* most-recent samples **without** removing them.

        If fewer than *n* samples are available, all available samples are
        returned (the result may be shorter than requested).
        """
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """Remove all samples from the buffer."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Validation helper
    # ------------------------------------------------------------------

    def _validate_input(self, data: np.ndarray) -> np.ndarray:
        """Coerce *data* into a 2-D ``(n_samples, n_channels)`` array."""
        arr = np.asarray(data, dtype=self.dtype)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 1-D or 2-D array, got {arr.ndim}-D array."
            )
        if arr.shape[1] != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, got {arr.shape[1]}."
            )
        return arr


__all__ = ["Buffer"]

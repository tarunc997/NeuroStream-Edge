"""Window generator interface for the windowing layer.

Defines the abstract :class:`WindowGenerator` contract. A window generator
extracts fixed-size, possibly overlapping segments ("windows") from a stream
of samples, ready for inference or training.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Optional

import numpy as np


class WindowGenerator(ABC):
    """Abstract base class for window generators.

    A window generator produces a sequence of fixed-shape windows. Each window
    is a 2-D array of shape ``(window_size, n_channels)``. Generators are
    iterable and also support an explicit :meth:`next` call.
    """

    @property
    @abstractmethod
    def window_size(self) -> int:
        """Number of samples per window."""
        raise NotImplementedError

    @property
    @abstractmethod
    def stride(self) -> int:
        """Number of new samples between consecutive windows."""
        raise NotImplementedError

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Number of channels per window."""
        raise NotImplementedError

    @abstractmethod
    def next(self) -> Optional[np.ndarray]:
        """Return the next available window, or ``None`` if insufficient data."""
        raise NotImplementedError

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            window = self.next()
            if window is None:
                break
            yield window

    def reset(self) -> None:
        """Reset any internal cursor state (optional override)."""
        return None


__all__ = ["WindowGenerator"]

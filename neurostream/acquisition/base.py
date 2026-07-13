"""Signal source interface for the acquisition layer.

Defines the abstract :class:`SignalSource` contract. The runtime depends only
on this interface, so any acquisition backend (simulator, BrainFlow, LSL, MNE)
can be substituted without changes to the runtime.

See ``docs/architecture/design_pattern.md`` -> "2. Strategy Pattern" and
"4. Adapter Pattern".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class SignalSource(ABC):
    """Abstract base class for a continuous biosignal source.

    A signal source produces a stream of multi-channel samples. The runtime
    calls :meth:`read` repeatedly to pull data through the pipeline.

    Signal-specific logic (EEG, ECG, EMG, PPG) lives entirely within concrete
    sources or their adapters — the runtime is signal-agnostic.
    """

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def sample_rate(self) -> float:
        """Sampling rate in Hz."""
        raise NotImplementedError

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Number of channels produced per sample."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """``True`` when the source is actively acquiring data."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    def start(self) -> None:
        """Begin acquiring data."""
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        """Stop acquiring data and release hardware resources."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    @abstractmethod
    def read(self, n_samples: Optional[int] = None) -> np.ndarray:
        """Read up to *n_samples* samples.

        Parameters
        ----------
        n_samples:
            Maximum number of samples to read. If ``None`` an
            implementation-specific default chunk is returned.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_read, n_channels)``.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "SignalSource":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


__all__ = ["SignalSource"]

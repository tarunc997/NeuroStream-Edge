"""Synthetic signal source for testing and development.

Generates realistic-looking multi-channel biosignals (sinusoids + noise) so
the full pipeline can be exercised without any physical hardware. This is the
default acquisition backend for examples, benchmarks, and unit tests.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from .base import SignalSource


class SimulatedSignalSource(SignalSource):
    """A deterministic, noise-injected synthetic signal generator.

    Parameters
    ----------
    sample_rate:
        Sampling rate in Hz.
    n_channels:
        Number of channels.
    frequencies:
        Per-channel dominant frequency in Hz. If a scalar, every channel uses
        the same frequency. If ``None``, channels are assigned increasing
        frequencies (1 Hz, 2 Hz, ...).
    noise_std:
        Standard deviation of additive Gaussian noise.
    amplitude:
        Peak amplitude of the sinusoidal component.
    dtype:
        Output dtype.
    seed:
        Optional seed for reproducible noise.

    Notes
    -----
    The generator maintains an internal sample counter so successive
    :meth:`read` calls produce a continuous, non-repeating waveform.
    """

    def __init__(
        self,
        sample_rate: float = 250.0,
        n_channels: int = 8,
        frequencies: Optional[np.ndarray] = None,
        noise_std: float = 0.1,
        amplitude: float = 1.0,
        dtype: np.dtype = np.float32,
        seed: Optional[int] = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")

        self._sample_rate = float(sample_rate)
        self._n_channels = int(n_channels)
        self._noise_std = float(noise_std)
        self._amplitude = float(amplitude)
        self._dtype = np.dtype(dtype)

        if frequencies is None:
            self._freqs = np.arange(1, n_channels + 1, dtype=np.float64)
        else:
            freqs = np.asarray(frequencies, dtype=np.float64)
            if freqs.ndim == 0:
                freqs = np.full(n_channels, float(freqs))
            if freqs.shape[0] != n_channels:
                raise ValueError(
                    f"frequencies length {freqs.shape[0]} != n_channels {n_channels}"
                )
            self._freqs = freqs

        self._rng = np.random.default_rng(seed)
        self._sample_index = 0
        self._running = False
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            self._running = True

    def stop(self) -> None:
        with self._lock:
            self._running = False

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def read(self, n_samples: Optional[int] = None) -> np.ndarray:
        """Generate and return *n_samples* synthetic samples.

        By default a single sample is returned. The generator advances its
        internal clock so consecutive calls are continuous in time.
        """
        if n_samples is None:
            n_samples = 1
        n_samples = int(n_samples)
        if n_samples <= 0:
            return np.empty((0, self._n_channels), dtype=self._dtype)

        with self._lock:
            start = self._sample_index
            stop = start + n_samples
            t = (np.arange(start, stop) / self._sample_rate).reshape(-1, 1)

            signal = self._amplitude * np.sin(
                2.0 * np.pi * self._freqs * t
            )
            if self._noise_std > 0:
                signal = signal + self._rng.normal(
                    0.0, self._noise_std, size=signal.shape
                )

            self._sample_index = stop
            return signal.astype(self._dtype, copy=False)

    def reset(self) -> None:
        """Reset the internal sample counter to zero."""
        with self._lock:
            self._sample_index = 0


__all__ = ["SimulatedSignalSource"]

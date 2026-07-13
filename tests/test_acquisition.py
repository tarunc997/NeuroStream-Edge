"""Tests for the acquisition layer (SimulatedSignalSource)."""

from __future__ import annotations

import numpy as np
import pytest

from neurostream.acquisition import SimulatedSignalSource


class TestSimulatedSignalSource:
    def test_properties(self):
        src = SimulatedSignalSource(sample_rate=100.0, n_channels=4)
        assert src.sample_rate == 100.0
        assert src.n_channels == 4
        assert not src.is_running

    def test_start_stop(self):
        src = SimulatedSignalSource()
        src.start()
        assert src.is_running
        src.stop()
        assert not src.is_running

    def test_read_shape(self):
        src = SimulatedSignalSource(sample_rate=250.0, n_channels=8)
        data = src.read(100)
        assert data.shape == (100, 8)

    def test_read_default_single_sample(self):
        src = SimulatedSignalSource(n_channels=2)
        data = src.read()
        assert data.shape == (1, 2)

    def test_continuity(self):
        """Successive reads should be continuous in time."""
        src = SimulatedSignalSource(
            sample_rate=100.0, n_channels=1, noise_std=0.0, seed=1
        )
        chunk1 = src.read(50)
        chunk2 = src.read(50)
        full = src.read(0)  # reset not called; should be empty
        # The two chunks concatenated should match a single 100-sample read
        # from a fresh source with the same seed.
        src2 = SimulatedSignalSource(
            sample_rate=100.0, n_channels=1, noise_std=0.0, seed=1
        )
        ref = src2.read(100)
        np.testing.assert_array_almost_equal(
            np.concatenate([chunk1, chunk2]), ref
        )

    def test_reproducible_with_seed(self):
        a = SimulatedSignalSource(n_channels=3, seed=7)
        b = SimulatedSignalSource(n_channels=3, seed=7)
        np.testing.assert_array_equal(a.read(50), b.read(50))

    def test_invalid_sample_rate(self):
        with pytest.raises(ValueError):
            SimulatedSignalSource(sample_rate=0)

    def test_context_manager(self):
        with SimulatedSignalSource() as src:
            assert src.is_running
        assert not src.is_running

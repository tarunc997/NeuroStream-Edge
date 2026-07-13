"""Tests for the storage layer (MemmapStorage, BinaryStorage)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from neurostream.storage import BinaryStorage, MemmapStorage


@pytest.fixture(params=[MemmapStorage, BinaryStorage])
def make_storage(tmp_path, request):
    """Factory fixture returning a fresh storage instance."""

    def _make(n_channels=4):
        ext = ".dat"
        path = str(tmp_path / f"data_{request.param.__name__}{ext}")
        return request.param(path, n_channels=n_channels)

    return _make


class TestStorageWriteRead:
    def test_write_and_count(self, make_storage):
        store = make_storage(n_channels=3)
        data = np.arange(15, dtype=np.float32).reshape(5, 3)
        n = store.write(data)
        assert n == 5
        assert store.n_samples == 5
        store.close()

    def test_read_all(self, make_storage):
        store = make_storage(n_channels=2)
        data = np.arange(10, dtype=np.float32).reshape(5, 2)
        store.write(data)
        out = store.read()
        np.testing.assert_array_equal(out, data)
        store.close()

    def test_read_range(self, make_storage):
        store = make_storage(n_channels=1)
        store.write(np.arange(10, dtype=np.float32).reshape(10, 1))
        out = store.read(2, 5)
        np.testing.assert_array_equal(out.flatten(), [2, 3, 4])
        store.close()

    def test_append_multiple(self, make_storage):
        store = make_storage(n_channels=1)
        store.write(np.array([[1.0], [2.0]]))
        store.write(np.array([[3.0], [4.0]]))
        assert store.n_samples == 4
        out = store.read()
        np.testing.assert_array_equal(out.flatten(), [1, 2, 3, 4])
        store.close()

    def test_wrong_channels(self, make_storage):
        store = make_storage(n_channels=2)
        with pytest.raises(ValueError):
            store.write(np.zeros((3, 5)))
        store.close()


class TestMemmapGrowth:
    def test_growth_beyond_initial_capacity(self, tmp_path):
        path = str(tmp_path / "grow.dat")
        store = MemmapStorage(path, n_channels=2, growth_factor=1.5)
        # Write more than the initial 1024-row capacity.
        big = np.random.randn(3000, 2).astype(np.float32)
        store.write(big)
        assert store.n_samples == 3000
        out = store.read()
        np.testing.assert_array_almost_equal(out, big)
        store.close()

    def test_reload_metadata(self, tmp_path):
        path = str(tmp_path / "reload.dat")
        store = MemmapStorage(path, n_channels=3)
        store.write(np.ones((10, 3), dtype=np.float32))
        store.close()

        store2 = MemmapStorage(path, n_channels=3, mode="r+")
        assert store2.n_samples == 10
        out = store2.read(0, 5)
        np.testing.assert_array_equal(out, np.ones((5, 3)))
        store2.close()

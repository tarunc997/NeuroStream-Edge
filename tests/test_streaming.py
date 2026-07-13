"""Tests for the streaming layer (RingBuffer, DequeBuffer)."""

from __future__ import annotations

import numpy as np
import pytest

from neurostream.streaming import DequeBuffer, RingBuffer


@pytest.fixture(params=[RingBuffer, DequeBuffer])
def buffer_cls(request):
    return request.param


class TestBufferBasics:
    def test_capacity_and_channels(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=3)
        assert buf.capacity == 10
        assert buf.n_channels == 3
        assert buf.size == 0
        assert buf.is_empty

    def test_invalid_capacity(self, buffer_cls):
        with pytest.raises(ValueError):
            buffer_cls(capacity=0, n_channels=2)

    def test_invalid_channels(self, buffer_cls):
        with pytest.raises(ValueError):
            buffer_cls(capacity=5, n_channels=0)


class TestBufferWriteRead:
    def test_write_and_size(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=2)
        data = np.arange(6, dtype=np.float32).reshape(3, 2)
        buf.write(data)
        assert buf.size == 3
        assert buf.total_written == 3

    def test_total_written_is_monotonic_past_capacity(self, buffer_cls):
        """total_written must keep growing once the buffer saturates."""
        buf = buffer_cls(capacity=3, n_channels=1)
        buf.write(np.array([[1.0], [2.0], [3.0]]))
        assert buf.total_written == 3
        # Overwrite oldest; size stays 3 but total_written keeps climbing.
        buf.write(np.array([[4.0]]))
        buf.write(np.array([[5.0]]))
        assert buf.size == 3
        assert buf.total_written == 5

    def test_read_fifo_order(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=1)
        buf.write(np.array([[1.0], [2.0], [3.0]]))
        out = buf.read(2)
        np.testing.assert_array_equal(out, [[1.0], [2.0]])
        assert buf.size == 1

    def test_read_all(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=1)
        buf.write(np.array([[1.0], [2.0]]))
        out = buf.read()
        assert out.shape == (2, 1)

    def test_read_more_than_available(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=1)
        buf.write(np.array([[1.0]]))
        out = buf.read(5)
        assert out.shape == (1, 1)

    def test_read_empty(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=2)
        out = buf.read(5)
        assert out.shape == (0, 2)


class TestBufferLatest:
    def test_latest_without_consuming(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=1)
        buf.write(np.array([[1.0], [2.0], [3.0]]))
        latest = buf.latest(2)
        np.testing.assert_array_equal(latest, [[2.0], [3.0]])
        assert buf.size == 3  # not consumed

    def test_latest_more_than_available(self, buffer_cls):
        buf = buffer_cls(capacity=10, n_channels=1)
        buf.write(np.array([[1.0], [2.0]]))
        latest = buf.latest(10)
        assert latest.shape == (2, 1)


class TestBufferOverflow:
    def test_overflow_overwrites_oldest(self, buffer_cls):
        buf = buffer_cls(capacity=3, n_channels=1)
        buf.write(np.array([[1.0], [2.0], [3.0]]))
        assert buf.is_full
        # Writing one more should overwrite the oldest (1.0).
        buf.write(np.array([[4.0]]))
        assert buf.size == 3
        snapshot = buf.read()
        np.testing.assert_array_equal(snapshot, [[2.0], [3.0], [4.0]])

    def test_write_batch_larger_than_capacity(self, buffer_cls):
        buf = buffer_cls(capacity=3, n_channels=1)
        buf.write(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]))
        assert buf.size == 3
        snapshot = buf.read()
        np.testing.assert_array_equal(snapshot, [[3.0], [4.0], [5.0]])


class TestBufferClear:
    def test_clear(self, buffer_cls):
        buf = buffer_cls(capacity=5, n_channels=1)
        buf.write(np.array([[1.0], [2.0]]))
        buf.clear()
        assert buf.size == 0
        assert buf.is_empty


class TestBufferValidation:
    def test_wrong_channel_count(self, buffer_cls):
        buf = buffer_cls(capacity=5, n_channels=2)
        with pytest.raises(ValueError):
            buf.write(np.array([[1.0, 2.0, 3.0]]))

    def test_single_sample_write(self, buffer_cls):
        buf = buffer_cls(capacity=5, n_channels=2)
        buf.write(np.array([1.0, 2.0]))  # 1-D treated as single sample
        assert buf.size == 1


class TestRingBufferWrapAround:
    """Ring-buffer-specific circular indexing tests."""

    def test_multiple_wrap_arounds(self):
        buf = RingBuffer(capacity=4, n_channels=1)
        for i in range(1, 13):  # write 12 samples into capacity-4 buffer
            buf.write(np.array([[float(i)]]))
        assert buf.size == 4
        out = buf.read()
        # Last 4 samples: 9, 10, 11, 12
        np.testing.assert_array_equal(out, [[9.0], [10.0], [11.0], [12.0]])

    def test_interleaved_write_read(self):
        buf = RingBuffer(capacity=5, n_channels=1)
        buf.write(np.array([[1.0], [2.0]]))
        buf.read(1)  # consume 1.0
        buf.write(np.array([[3.0], [4.0], [5.0], [6.0]]))
        # buffer should hold 2,3,4,5,6
        out = buf.read()
        np.testing.assert_array_equal(
            out, [[2.0], [3.0], [4.0], [5.0], [6.0]]
        )

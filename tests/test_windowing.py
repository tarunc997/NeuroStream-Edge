"""Tests for the windowing layer (SlidingWindowGenerator)."""

from __future__ import annotations

import numpy as np
import pytest

from neurostream.streaming import RingBuffer
from neurostream.windowing import SlidingWindowGenerator


class TestSlidingWindowGenerator:
    def test_properties(self):
        buf = RingBuffer(capacity=100, n_channels=4)
        gen = SlidingWindowGenerator(buf, window_size=50, stride=10)
        assert gen.window_size == 50
        assert gen.stride == 10
        assert gen.n_channels == 4

    def test_no_window_until_full(self):
        buf = RingBuffer(capacity=100, n_channels=2)
        gen = SlidingWindowGenerator(buf, window_size=50, stride=10)
        buf.write(np.zeros((40, 2)))
        assert gen.next() is None

    def test_first_window_at_full(self):
        buf = RingBuffer(capacity=100, n_channels=2)
        gen = SlidingWindowGenerator(buf, window_size=50, stride=10)
        buf.write(np.arange(50 * 2, dtype=np.float32).reshape(50, 2))
        window = gen.next()
        assert window is not None
        assert window.shape == (50, 2)

    def test_stride_controls_emission(self):
        buf = RingBuffer(capacity=200, n_channels=1)
        gen = SlidingWindowGenerator(buf, window_size=50, stride=20)
        buf.write(np.zeros((50, 1)))  # prime
        w1 = gen.next()
        assert w1 is not None
        # Not enough new samples yet.
        buf.write(np.zeros((10, 1)))
        assert gen.next() is None
        # Now enough.
        buf.write(np.zeros((10, 1)))
        w2 = gen.next()
        assert w2 is not None

    def test_window_contains_latest_data(self):
        buf = RingBuffer(capacity=200, n_channels=1)
        gen = SlidingWindowGenerator(buf, window_size=5, stride=5)
        buf.write(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]))
        w = gen.next()
        np.testing.assert_array_equal(w.flatten(), [1, 2, 3, 4, 5])
        buf.write(np.array([[6.0], [7.0], [8.0], [9.0], [10.0]]))
        w = gen.next()
        np.testing.assert_array_equal(w.flatten(), [6, 7, 8, 9, 10])

    def test_invalid_window_size(self):
        buf = RingBuffer(capacity=10, n_channels=1)
        with pytest.raises(ValueError):
            SlidingWindowGenerator(buf, window_size=0, stride=1)

    def test_window_larger_than_buffer(self):
        buf = RingBuffer(capacity=10, n_channels=1)
        with pytest.raises(ValueError):
            SlidingWindowGenerator(buf, window_size=20, stride=1)

    def test_iteration_streaming(self):
        """Iteration emits one window per stride of *new* data."""
        buf = RingBuffer(capacity=200, n_channels=1)
        gen = SlidingWindowGenerator(buf, window_size=10, stride=10)
        windows = []
        for i in range(3):
            buf.write(np.arange(10, dtype=np.float32).reshape(10, 1) + i * 10)
            w = gen.next()
            assert w is not None
            windows.append(w)
        # No more new data -> iteration stops.
        assert gen.next() is None
        assert len(windows) == 3
        # Each window should reflect its stride boundary.
        np.testing.assert_array_equal(windows[0].flatten(), np.arange(10))
        np.testing.assert_array_equal(windows[2].flatten(), np.arange(20, 30))

    def test_emits_after_buffer_is_full(self):
        """Regression: windows must keep emitting once the buffer saturates.

        ``buffer.size`` caps at ``capacity``, so new-data detection must rely
        on the monotonic ``total_written`` counter. Before the fix this test
        failed because ``new_samples`` was always 0 once the buffer was full.
        """
        buf = RingBuffer(capacity=100, n_channels=2)
        gen = SlidingWindowGenerator(buf, window_size=50, stride=10)

        # Fill exactly to capacity.
        buf.write(np.arange(100 * 2, dtype=np.float32).reshape(100, 2))
        assert gen.next() is not None  # primes and emits

        # Write well past capacity in stride-sized chunks.
        emitted = 0
        for i in range(5):
            buf.write(np.full((10, 2), float(i), dtype=np.float32))
            w = gen.next()
            if w is not None:
                emitted += 1
        assert emitted == 5
        assert buf.size == 100  # saturated
        assert buf.total_written == 150  # monotonic, unsaturated

    def test_latest_window_reflects_overwritten_data(self):
        """After saturation, emitted windows must contain the newest samples."""
        buf = RingBuffer(capacity=10, n_channels=1)
        gen = SlidingWindowGenerator(buf, window_size=10, stride=5)
        buf.write(np.full((10, 1), 1.0, dtype=np.float32))  # fill
        gen.next()  # prime
        buf.write(np.full((5, 1), 2.0, dtype=np.float32))  # overwrite 5 oldest
        w = gen.next()
        assert w is not None
        # 5 oldest (1.0) overwritten by 2.0 -> window is [1,1,1,1,1,2,2,2,2,2]
        np.testing.assert_array_equal(
            w.flatten(), [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        )

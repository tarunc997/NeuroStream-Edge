"""Streaming layer — fixed-memory buffers for continuous biosignal data.

The streaming layer sits between acquisition and windowing. It provides
fixed-capacity buffers that absorb bursts and decouple producer/consumer
timing, all behind a common :class:`~neurostream.streaming.base.Buffer`
interface (Strategy pattern).

Implementations
---------------
* :class:`RingBuffer` — NumPy-backed circular buffer (primary).
* :class:`DequeBuffer` — ``collections.deque``-backed buffer (reference).
* :class:`SharedMemoryBuffer` — cross-process shared-memory buffer.
"""

from .base import Buffer
from .deque_buffer import DequeBuffer
from .ring_buffer import RingBuffer
from .shared_memory_buffer import SharedMemoryBuffer

__all__ = [
    "Buffer",
    "RingBuffer",
    "DequeBuffer",
    "SharedMemoryBuffer",
]

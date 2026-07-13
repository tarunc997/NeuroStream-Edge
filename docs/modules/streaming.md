# Streaming Layer

> **Interface:** [`Buffer`](../../neurostream/streaming/base.py)
> **Package:** `neurostream.streaming`
> **Patterns:** [Strategy](../architecture/design_pattern.md#2-strategy-pattern)

## Role

The streaming layer sits between acquisition and windowing. It provides
**fixed-capacity** buffers that absorb bursts and decouple producer/consumer
timing. Memory is allocated exactly once; when a buffer is full, the oldest
samples are overwritten (circular semantics), giving O(1) writes and reads with
zero per-sample allocation — ideal for low-latency, fixed-memory edge execution.

```text
SignalSource ──▶ Buffer.write() ──▶ WindowGenerator peeks via Buffer.latest()
```

## Interface

Every buffer implements the abstract [`Buffer`](../../neurostream/streaming/base.py)
contract:

| Member | Kind | Description |
|--------|------|-------------|
| `capacity` | property | Maximum samples the buffer can hold |
| `n_channels` | property | Channels per sample |
| `dtype` | property | Numeric dtype of stored samples |
| `size` | property | Samples currently stored (saturates at `capacity`) |
| `total_written` | property | Monotonic count of samples ever written (never saturates) |
| `write(data)` | method | Append `(n_samples, n_channels)` (or a single sample); returns count written |
| `read(n=None)` | method | Remove and return up to `n` oldest samples (FIFO) |
| `latest(n)` | method | Return the `n` newest samples **without** removing them |
| `clear()` | method | Remove all samples |

Derived helpers: `is_empty`, `is_full`, `available`, `__len__`.

### `size` vs `total_written`

This distinction is critical:

- **`size`** caps at `capacity`. Once full, it stops growing even as new data
  overwrites old data.
- **`total_written`** is a **monotonic** counter that never saturates. It is the
  correct signal for detecting *new* data after the buffer is full, and is what
  the [windowing layer](windowing.md) uses to decide when to emit the next
  window.

## Implementations

### `RingBuffer` — primary

A thread-safe, NumPy-backed circular buffer. Memory is pre-allocated as a single
`(capacity, n_channels)` array and reused by wrapping a head index around the
end. All public methods are guarded by a `threading.RLock`, so it can be shared
between an acquisition thread and a consumer thread.

- Fast path: contiguous write with no wrap-around.
- Slow path: write splits across the array boundary.
- Oversized batches (`n > capacity`) keep only the most-recent `capacity`
  samples.

```python
from neurostream import RingBuffer
import numpy as np

buf = RingBuffer(capacity=2500, n_channels=8)
buf.write(np.zeros((100, 8)))
buf.size             # 100
buf.latest(50)       # (50, 8), newest samples, not consumed
buf.read(50)         # (50, 8), oldest samples, removed
```

### `DequeBuffer` — reference

Backed by `collections.deque(maxlen=...)`. Simpler than the ring buffer but with
slightly higher per-sample overhead due to Python-object boxing. Useful as a
correctness cross-check and for benchmarking comparisons.

### `SharedMemoryBuffer` — cross-process

Backed by `multiprocessing.shared_memory`, allowing acquisition and inference to
run in **separate processes**. Head, size, and `total_written` are stored in the
shared block alongside the sample data, so all attached processes observe the
same state.

> **Cross-process locking caveat:** the default lock is a `threading.RLock`,
> which only synchronises threads *within a single process*. For genuine
> cross-process safety, pass a shared `multiprocessing.Lock` /
> `multiprocessing.RLock` via the `lock=` parameter to **every** process that
> attaches to the same block. Call `close()` when finished and `unlink()` on the
> owning process to release the OS resource.

```python
from neurostream import SharedMemoryBuffer

owner = SharedMemoryBuffer(capacity=1000, n_channels=4)   # creates the block
name = owner.name
# ...pass `name` (and a shared lock) to another process...
attached = SharedMemoryBuffer(capacity=1000, n_channels=4, name=name)
```

## Choosing a buffer

| Need | Use |
|------|-----|
| Lowest latency, single process | `RingBuffer` |
| Simple reference / correctness checks | `DequeBuffer` |
| Acquisition and inference in separate processes | `SharedMemoryBuffer` |

## Design notes

- The runtime depends only on `Buffer`, so buffers are interchangeable
  (Strategy pattern) with no runtime changes.
- Input validation (`_validate_input`) coerces 1-D samples to `(1, n_channels)`
  and enforces the channel count, raising `ValueError` on mismatch.
- All implementations are **fixed-memory**: once allocated, storage never grows.

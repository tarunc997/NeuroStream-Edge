# Windowing Layer

> **Interface:** [`WindowGenerator`](../../neurostream/windowing/base.py)
> **Package:** `neurostream.windowing`
> **Patterns:** [Strategy](../architecture/design_pattern.md#2-strategy-pattern)

## Role

The windowing layer extracts fixed-size, possibly-overlapping segments
("windows") from the streaming buffer, ready for inference or training. This is
the standard strategy for online inference: every *stride* new samples, a fresh
window of *window_size* samples is emitted.

```text
Buffer ──▶ WindowGenerator.next() ──▶ (window_size, n_channels) window
```

## Interface

Every generator implements the abstract [`WindowGenerator`](../../neurostream/windowing/base.py)
contract:

| Member | Kind | Description |
|--------|------|-------------|
| `window_size` | property | Samples per window |
| `stride` | property | New samples required between consecutive windows |
| `n_channels` | property | Channels per window |
| `next()` | method | Return the next ready window, or `None` if insufficient data |
| `__iter__` | protocol | Iterate windows until `next()` returns `None` |
| `reset()` | method | Reset internal cursor state (optional override) |

A window is a 2-D array of shape `(window_size, n_channels)`. `next()` is
**non-blocking**: it returns `None` rather than waiting when no window is ready.

## Implementation

### `SlidingWindowGenerator`

Generates overlapping windows by **peeking** at the latest `window_size` samples
via [`Buffer.latest()`](streaming.md#interface) — it never consumes data from the
buffer.

**Emission logic:**

1. **Prime** — wait until the buffer holds at least one full window
   (`size >= window_size`), then emit it.
2. **Stride** — thereafter, emit a new window once at least `stride` *new*
   samples have arrived since the last emission.

**Saturation-safe new-data detection.** New data is measured with the buffer's
monotonic [`total_written`](streaming.md#size-vs-total_written) counter — **not**
`size`, which saturates at `capacity`. This is essential: once a ring buffer is
full it keeps overwriting old data while `size` stays pinned at `capacity`.
Using `size` would make `new_samples` permanently `0` and stall emission;
`total_written` keeps climbing, so windows are emitted continuously for the
lifetime of the stream.

```python
from neurostream import RingBuffer, SlidingWindowGenerator
import numpy as np

buf = RingBuffer(capacity=1000, n_channels=4)
gen = SlidingWindowGenerator(buf, window_size=250, stride=50)

buf.write(np.zeros((250, 4)))
w = gen.next()          # primes and emits the first (250, 4) window

buf.write(np.zeros((50, 4)))
w = gen.next()          # 50 new samples >= stride → emits again
```

### Parameters

| Parameter | Constraint | Meaning |
|-----------|------------|---------|
| `buffer` | — | The source `Buffer` to read from |
| `window_size` | `> 0`, `<= buffer.capacity` | Samples per window |
| `stride` | `> 0` | New samples between windows; `stride < window_size` → overlap |

## Worked example

With `window_size=250`, `stride=50` over a continuous stream:

```text
samples:   |0········250|··········|··········|··········| ...
windows:                w0         w1         w2         w3
                        (every 50 new samples)
```

- `w0` emitted once 250 samples are available.
- `w1` emitted 50 samples later (overlaps `w0` by 200 samples).
- Emission continues indefinitely, including after the buffer fills.

## Design notes

- The generator is **read-only** with respect to the buffer; it never removes
  samples, so the same data remains available to other consumers.
- Because it relies on `total_written`, it works correctly with **any** `Buffer`
  implementation, including the overwriting `RingBuffer` and `DequeBuffer`.
- `reset()` returns the generator to the unprimed state for reuse with a cleared
  buffer.

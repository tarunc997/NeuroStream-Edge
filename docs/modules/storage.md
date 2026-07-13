# Storage Layer

> **Interface:** [`StorageBackend`](../../neurostream/storage/base.py)
> **Package:** `neurostream.storage`
> **Patterns:** [Strategy](../architecture/design_pattern.md#2-strategy-pattern)

## Role

Storage belongs to the **offline** data pipeline, intentionally separated from
the online inference runtime. It appends continuous sample streams to persistent
storage and supports random/sequential reads for offline dataset generation and
training. The online runtime can optionally record raw data, but **never
depends** on a specific storage format.

```text
SignalSource ──▶ StorageBackend.write() ──▶ persistent file
                                          ──▶ StorageBackend.read(start, stop) ──▶ windows / training
```

## Interface

Every backend implements the abstract [`StorageBackend`](../../neurostream/storage/base.py)
contract:

| Member | Kind | Description |
|--------|------|-------------|
| `n_channels` | property | Channels stored per sample |
| `dtype` | property | Storage dtype |
| `n_samples` | property | Total samples currently stored |
| `write(data)` | method | Append `(n_samples, n_channels)`; returns count written |
| `read(start=0, stop=None)` | method | Read the half-open range `[start, stop)` |
| `flush()` | method | Flush buffered data to the underlying medium |
| `close()` | method | Close and release resources |
| `__enter__` / `__exit__` | protocol | Context-managed close |

## Implementations

### `MemmapStorage` — primary

A growable array backed by [`numpy.memmap`](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html).
Memory-mapping allows datasets **larger than RAM** to be read efficiently with
random access — ideal for offline window generation and training.

- The data file grows as samples are written. When capacity is exhausted it is
  reallocated to `current_capacity * growth_factor` (default 1.5), amortising
  reallocation cost. Existing data is preserved across reallocation.
- A companion `.meta.json` file records shape, dtype, count, and capacity so a
  dataset can be reopened later. Metadata is persisted on `flush()` / `close()`
  (and after capacity growth), not on every write, to keep the hot path free of
  per-batch disk I/O.
- Reopen an existing dataset with `mode="r+"`; the metadata is loaded
  automatically.

```python
from neurostream import MemmapStorage
import numpy as np

with MemmapStorage("recording.dat", n_channels=4) as store:
    store.write(np.random.randn(1000, 4).astype(np.float32))
    data = store.read(0, 500)     # (500, 4)

# Later, reopen:
store = MemmapStorage("recording.dat", n_channels=4, mode="r+")
print(store.n_samples)
```

### `BinaryStorage`

A simpler append-only backend that writes sample bytes directly to a raw binary
file using a fixed dtype. Lighter-weight than the memmap backend but without
random-access growth management — it just appends bytes. The existing sample
count is inferred from the file size when opened in append mode.

```python
from neurostream import BinaryStorage

with BinaryStorage("raw.bin", n_channels=4) as store:
    store.write(data)
    chunk = store.read(0, 100)
```

## Choosing a backend

| Need | Use |
|------|-----|
| Datasets larger than RAM, random access, reopenable | `MemmapStorage` |
| Simple append-only recording, minimal overhead | `BinaryStorage` |

## Design notes

- Both backends validate input shape and raise `ValueError` on channel-count
  mismatch; 1-D inputs are treated as a single sample.
- Storage is **format-independent** from the caller's perspective — only the
  `StorageBackend` interface matters. Future formats (HDF5, Zarr) can be added
  by implementing the interface.
- The online runtime treats storage as optional and calls `flush()` on shutdown.

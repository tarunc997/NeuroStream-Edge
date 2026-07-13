"""Example: benchmarking buffer write throughput.

Compares the ``RingBuffer``, ``DequeBuffer`` and ``SharedMemoryBuffer`` write
performance, demonstrating the benchmarking layer.

The ``SharedMemoryBuffer`` is backed by a :mod:`multiprocessing.shared_memory`
block. Unlike the in-process buffers it owns an OS resource, so it must be
``close()``-d on every process that attaches to it and ``unlink()``-d once on
the owning process to release the block. The example wraps it in a
``try/finally`` so the block is always cleaned up even if an error occurs.

Run with::

    python examples/benchmark_buffers.py
"""

from __future__ import annotations

import neurostream as ns


def main() -> None:
    capacity = 5000
    n_channels = 32
    batch = 1

    # In-process buffers (no external resources to manage).
    buffers = {
        "RingBuffer": ns.RingBuffer(capacity, n_channels),
        "DequeBuffer": ns.DequeBuffer(capacity, n_channels),
    }

    print(f"Buffer write benchmark (capacity={capacity}, "
          f"channels={n_channels}, batch={batch})\n")

    for name, buf in buffers.items():
        result = ns.benchmark_buffer(buf, batch_size=batch, iterations=50000)
        s = result.summary()
        print(f"{name:14s}  throughput={s['throughput_ops']:>12.0f} ops/s  "
              f"mean={s['mean_time_s'] * 1e6:>8.2f} us  "
              f"p99={s['p99_s'] * 1e6:>8.2f} us")

    # ------------------------------------------------------------------
    # SharedMemoryBuffer — owns an OS resource, so manage its lifecycle.
    # ------------------------------------------------------------------
    shm_buf = ns.SharedMemoryBuffer(capacity, n_channels)
    try:
        print(f"\nSharedMemoryBuffer block name: {shm_buf.name!r}")
        result = ns.benchmark_buffer(shm_buf, batch_size=batch, iterations=50000)
        s = result.summary()
        name = "SharedMemory"
        print(f"{name:14s}  throughput={s['throughput_ops']:>12.0f} ops/s  "
              f"mean={s['mean_time_s'] * 1e6:>8.2f} us  "
              f"p99={s['p99_s'] * 1e6:>8.2f} us")
    finally:
        # Close the local handle, then unlink the block on the owner so the
        # OS resource is freed (do not call unlink() from non-owning processes).
        shm_buf.close()
        shm_buf.unlink()


if __name__ == "__main__":
    main()

"""Example: offline data recording with storage + window generation.

Demonstrates the offline pipeline::

    SimulatedSignalSource → MemmapStorage → window read-back

Run with::

    python examples/offline_recording.py
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

import neurostream as ns


def main() -> None:
    source = ns.SimulatedSignalSource(sample_rate=250.0, n_channels=4, seed=0)

    # Record 5 seconds of synthetic data to a memmap file.
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "recording.dat")
        storage = ns.MemmapStorage(data_path, n_channels=4)

        source.start()
        total = 0
        target = int(250.0 * 5)  # 5 seconds
        while total < target:
            chunk = source.read(250)
            storage.write(chunk)
            total += chunk.shape[0]
        source.stop()
        storage.flush()
        print(f"Recorded {storage.n_samples} samples to {data_path}")

        # Read back and generate non-overlapping windows for "training".
        all_data = storage.read()
        window_size = 250
        n_windows = all_data.shape[0] // window_size
        windows = all_data[: n_windows * window_size].reshape(
            n_windows, window_size, 4
        )
        print(f"Generated {n_windows} windows of shape {windows.shape[1:]}")
        print(f"Per-window mean (ch 0): {windows[:, :, 0].mean(axis=1)[:5]} ...")

        storage.close()


if __name__ == "__main__":
    main()

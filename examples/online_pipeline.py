"""Example: minimal online inference pipeline.

Demonstrates the full Pipeline + Dependency Injection + Observer pattern flow::

    SimulatedSignalSource → RingBuffer → SlidingWindowGenerator → DummyInferenceEngine

Run with::

    python examples/online_pipeline.py
"""

from __future__ import annotations

import time

import neurostream as ns


def main() -> None:
    # --- Dependency injection: build each component independently ---
    source = ns.SimulatedSignalSource(
        sample_rate=250.0, n_channels=8, seed=42
    )
    buffer = ns.RingBuffer(capacity=2500, n_channels=8)  # 10 s @ 250 Hz
    window = ns.SlidingWindowGenerator(
        buffer, window_size=250, stride=50  # 1 s window, 0.2 s stride
    )
    engine = ns.DummyInferenceEngine(n_outputs=3)

    # --- Observability: subscribe observers to the event bus ---
    bus = ns.EventBus()
    logger = ns.Logger()
    metrics = ns.Metrics()
    profiler = ns.Profiler()
    bus.subscribe("*", logger)  # "*" == ALL_EVENTS
    bus.subscribe("*", metrics)
    bus.subscribe("*", profiler)

    # --- Runtime: wire components together via DI ---
    runtime = ns.Runtime(
        source=source,
        buffer=buffer,
        window=window,
        inference=engine,
        event_bus=bus,
        read_chunk=10,
    )

    # --- Run for 2 seconds ---
    print("Running online pipeline for 2 seconds...")
    runtime.start()
    time.sleep(2.0)
    runtime.stop()

    # --- Report ---
    print(f"\nPredictions generated: {len(runtime.predictions)}")
    if runtime.predictions:
        print(f"Last prediction: {runtime.predictions[-1]}")
    print(f"\nMetrics counters: {metrics.counters}")
    print(f"Throughput: { {k: f'{v:.1f}/s' for k, v in metrics.throughput().items()} }")
    print(f"\nProfiler summary: {profiler.summary()}")


if __name__ == "__main__":
    main()

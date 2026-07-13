# Runtime Layer

> **Classes:** [`Runtime`](../../neurostream/runtime/runtime.py), [`EventBus`](../../neurostream/runtime/events.py), [`Event`](../../neurostream/runtime/events.py), [`Observer`](../../neurostream/runtime/events.py)
> **Package:** `neurostream.runtime`
> **Patterns:** [Pipeline](../architecture/design_pattern.md#1-pipeline-pattern), [Dependency Injection](../architecture/design_pattern.md#3-dependency-injection), [Observer](../architecture/design_pattern.md#6-observer-pattern)

## Role

The runtime is the **orchestration core**. It coordinates all subsystems through
dependency injection and never instantiates its own dependencies — every
component is provided externally. This is the project's central principle:

> **The runtime coordinates components. Components should not depend on each other.**

It implements the Pipeline pattern and publishes events to an `EventBus`
(Observer pattern) so observers consume them independently.

```text
SignalSource → Buffer → WindowGenerator → InferenceEngine → Prediction
                                   │
                            EventBus ──▶ Logger · Profiler · Metrics
```

## `Runtime`

The online inference orchestrator. All dependencies are injected:

| Parameter | Type | Description |
|-----------|------|-------------|
| `source` | `SignalSource` | Provides continuous samples |
| `buffer` | `Buffer` | Absorbs the sample stream |
| `window` | `WindowGenerator` | Produces inference-ready windows |
| `inference` | `InferenceEngine` | Produces predictions |
| `storage` | `StorageBackend?` | Optional offline recording |
| `event_bus` | `EventBus?` | Created fresh if omitted |
| `read_chunk` | `int` | Samples pulled per acquisition tick |
| `idle_sleep` | `float` | Sleep when no window is ready (avoids busy-spinning) |

### Lifecycle

- `start()` — starts the source and launches the acquisition/inference loop in a
  **background daemon thread**. Idempotent (a second call is a no-op).
- `stop(timeout=5.0)` — signals the loop to stop, joins the thread, stops the
  source, flushes optional storage, and emits `RUNTIME_STOPPED`.
- `run_for(duration)` — convenience: run for `duration` seconds then stop,
  returning the predictions produced.
- Context-manager support (`with Runtime(...) as rt:`).

### The tick loop (Pipeline pattern)

Each iteration of the background loop runs `_tick()`:

1. **Acquisition** — `source.read(read_chunk)`; emit `SAMPLE_RECEIVED`.
2. **Storage** *(optional)* — `storage.write(data)`.
3. **Streaming** — `buffer.write(data)`; emit `BUFFER_WRITE`, and
   `BUFFER_OVERFLOW` if the batch exceeded capacity **or** the buffer was already
   full (silent overwrite).
4. **Windowing** — `window.next()`; if `None`, sleep `idle_sleep` and continue.
   Otherwise emit `WINDOW_GENERATED`.
5. **Inference** — emit `INFERENCE_STARTED`, time `inference.predict(window)`,
   emit `INFERENCE_COMPLETED` with latency, and store the prediction.

Errors in the loop are caught and emitted as `RUNTIME_ERROR` (with a brief
back-off), so a failing tick never kills the runtime.

```python
import neurostream as ns

source = ns.SimulatedSignalSource(sample_rate=250.0, n_channels=8, seed=42)
buffer = ns.RingBuffer(capacity=2500, n_channels=8)
window = ns.SlidingWindowGenerator(buffer, window_size=250, stride=50)
engine = ns.DummyInferenceEngine(n_outputs=3)

runtime = ns.Runtime(source, buffer, window, engine, read_chunk=10)
preds = runtime.run_for(2.0)      # run 2 seconds, return predictions
```

### Prediction callbacks

Register a callback invoked with each new prediction:

```python
runtime.on_prediction(lambda p: print("prediction:", p))
```

`runtime.predictions` returns a thread-safe copy of all predictions so far.

## Event system

### `EventBus`

A thread-safe publish/subscribe bus. Observers subscribe to a specific event
type or to `ALL_EVENTS` (`"*"`) to receive every event. Publishing is
synchronous; observers are notified in subscription order. **Exceptions raised
by an observer are logged and never interrupt other observers** — the bus stays
alive.

| Method | Description |
|--------|-------------|
| `subscribe(event_type, observer)` | Register an observer |
| `unsubscribe(event_type, observer)` | Remove an observer |
| `publish(event)` | Notify matching subscribers |
| `emit(event_type, **data)` | Create and publish an event in one call |
| `clear()` | Remove all subscribers |

An `observer` is either an [`Observer`](../../neurostream/runtime/events.py) subclass
(implementing `on_event`) or any `callable(event) -> None`.

### `Event`

An immutable (`frozen=True`) dataclass: `type` (str), `timestamp`
(`time.monotonic()`), and `data` (dict payload).

### Well-known event types

| Constant | When emitted |
|----------|--------------|
| `SAMPLE_RECEIVED` | Samples pulled from the source |
| `BUFFER_WRITE` | Samples written to the buffer |
| `BUFFER_OVERFLOW` | Batch exceeded capacity, or silent overwrite of a full buffer |
| `WINDOW_GENERATED` | A new inference window was produced |
| `INFERENCE_STARTED` / `INFERENCE_COMPLETED` | Around each prediction (with latency) |
| `RUNTIME_STARTED` / `RUNTIME_STOPPED` | Runtime lifecycle |
| `RUNTIME_ERROR` | A tick raised an exception |

## Design notes

- The runtime owns **no concrete component**; everything is injected, making it
  fully testable with simulators and dummy engines.
- Instrumentation (logging, profiling, metrics) is entirely decoupled via the
  event bus and never sits in the execution path.
- The single-writer design (one acquisition thread writes to the buffer) makes
  the overflow check race-free in practice.

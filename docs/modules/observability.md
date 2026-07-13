# Observability Layer

> **Interface:** [`Observer`](../../neurostream/runtime/events.py)
> **Package:** `neurostream.observability`
> **Patterns:** [Observer](../architecture/design_pattern.md#6-observer-pattern)

## Role

Observability keeps logging, profiling, and metrics collection **out of the
runtime's hot path**. Observers subscribe to the [runtime event bus](runtime.md#event-system)
and consume events independently. Adding or removing instrumentation never
requires changing the runtime.

```text
Runtime ──emit()──▶ EventBus ──▶ ┌─ Logger
                                 ├─ Profiler
                                 └─ Metrics
```

## Interface

Every observer implements the abstract [`Observer`](../../neurostream/runtime/events.py)
contract:

| Member | Kind | Description |
|--------|------|-------------|
| `on_event(event)` | method | Handle a single [`Event`](runtime.md#event) |

An observer may also be any plain callable with the signature
`(event: Event) -> None`. Subscribe to `ALL_EVENTS` (`"*"`) to receive every
event, or to a specific event type for targeted instrumentation.

## Observers

### `Logger`

Formats events and forwards them to a logging sink — either a standard
`logging.Logger` (default: the `"neurostream"` logger) or a callable accepting a
formatted message string. An optional `event_types` filter restricts which
events are logged.

```python
from neurostream import Logger, EventBus

bus = EventBus()
bus.subscribe("*", Logger())                       # logs every event
bus.subscribe("inference_completed", Logger(level=20))   # targeted
```

Output format: `[event_type] key=value, key=value` (data keys sorted).

### `Profiler`

Measures wall-clock durations by pairing `*_started` and `*_completed` events.
The default stage pairs `INFERENCE_STARTED` with `INFERENCE_COMPLETED`; custom
stage pairs can be supplied.

```python
from neurostream import Profiler

profiler = Profiler()
bus.subscribe("*", profiler)
# ...run the runtime...
print(profiler.summary())
# {'inference': {'count': ..., 'mean': ..., 'std': ..., 'min': ..., 'max': ..., 'total': ...}}
```

`durations(stage)` returns the raw list of elapsed seconds; `reset()` clears
recorded data.

### `Metrics`

Aggregates running counters and gauges derived from events — throughput,
buffer-fill, and inference-rate monitoring without coupling collection logic
into the runtime. Thread-safe.

Tracked counters (keyed by event):

| Counter | Source event | Increments by |
|---------|--------------|---------------|
| `samples_received` | `SAMPLE_RECEIVED` | `n_samples` |
| `buffer_writes` | `BUFFER_WRITE` | `n_samples` |
| `buffer_overflows` | `BUFFER_OVERFLOW` | `n_lost` / `n_overwritten` |
| `windows_generated` | `WINDOW_GENERATED` | 1 |
| `inferences` | `INFERENCE_COMPLETED` | 1 |

```python
from neurostream import Metrics

metrics = Metrics()
bus.subscribe("*", metrics)
# ...run the runtime...
print(metrics.counters)
print(metrics.throughput())   # per-second rates
print(metrics.elapsed)        # wall-clock seconds between first/last event
```

## Design notes

- Observers are **fully decoupled**: the runtime has no knowledge of which (if
  any) observers are attached.
- The event bus **never lets an observer break the runtime** — exceptions are
  logged (with traceback) and swallowed, so a faulty observer cannot stall the
  pipeline.
- Because timestamps use `time.monotonic()`, profiler durations and metrics
  elapsed times are immune to system-clock adjustments.
- Custom observers are trivial to add — subclass `Observer` (or pass a callable)
  and `subscribe` to the bus.

# NeuroStream-Edge Documentation Index

Welcome to the NeuroStream-Edge documentation. This directory contains the
architectural reference and per-module guides for the runtime.

For installation and end-to-end examples, see the top-level
[README](../README.md).

## Architecture

- [**Design Patterns**](architecture/design_pattern.md) — the architectural
  patterns (Pipeline, Strategy, Dependency Injection, Adapter, Factory,
  Observer) and design decisions used across the codebase.

## Module Reference

Each guide covers a layer's purpose, its abstract interface, the concrete
implementations and their trade-offs, and runnable usage examples.

| Module | Guide | Interface | Role |
|--------|-------|-----------|------|
| Acquisition | [acquisition.md](modules/acquisition.md) | `SignalSource` | Continuous sample streams from sensors or simulators |
| Streaming | [streaming.md](modules/streaming.md) | `Buffer` | Fixed-capacity, overwrite-on-full buffers |
| Windowing | [windowing.md](modules/windowing.md) | `WindowGenerator` | Overlapping inference-ready windows |
| Models | [models.md](modules/models.md) | `InferenceEngine` | Model-agnostic prediction backends |
| Storage | [storage.md](modules/storage.md) | `StorageBackend` | Offline dataset recording / playback |
| Runtime | [runtime.md](modules/runtime.md) | — | Pipeline orchestration + event system |
| Observability | [observability.md](modules/observability.md) | `Observer` | Decoupled logging, profiling, metrics |
| Benchmarking | [benchmarking.md](modules/benchmarking.md) | — | Throughput & latency characterisation |

## Pipeline context

```text
                Runtime (orchestrator)
                        │
       ┌────────────────┼────────────────┐
       ▼                ▼                ▼
 Acquisition       Streaming        Windowing
 (SignalSource)     (Buffer)     (WindowGenerator)
       │                │                │
       └────────────────┼────────────────┘
                        ▼
                 Models (InferenceEngine)
                        │
                  Storage (offline)

   Observability (Logger · Profiler · Metrics) ← Runtime events
   Benchmarking  (per-component measurement)
```

## Conventions

- Every layer exposes an **abstract interface**; the runtime depends only on
  interfaces, never on concrete implementations.
- Implementations are **replaceable** (Strategy pattern) and created through
  **factories** where appropriate.
- Instrumentation is **decoupled** via the Observer pattern — it never sits in
  the execution hot path.

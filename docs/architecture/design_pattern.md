# Design Patterns

> **Purpose**
>
> This document defines the architectural patterns used throughout NeuroStream-Edge.
>
> The goal is consistency. Every subsystem should solve a well-defined engineering problem while remaining modular, testable, and replaceable.
>
> If a new component does not naturally fit these patterns, the design should be revisited before implementation.

---

# Architectural Philosophy

NeuroStream-Edge is built around a simple principle:

> **The runtime coordinates components. Components should not depend on each other.**

Every subsystem communicates through interfaces rather than concrete implementations.

This enables:

* Independent development
* Easier testing
* Hardware independence
* Model independence
* Signal independence
* Future extensibility

---

# 1. Pipeline Pattern

## Why?

A biosignal inference system is fundamentally a data pipeline.

A continuous signal flows through a sequence of processing stages before producing a prediction.

```
Signal
    ↓
Acquisition
    ↓
Streaming
    ↓
Windowing
    ↓
Inference
    ↓
Prediction
```

Each stage performs one transformation and passes the result to the next stage.

## Used In

* Runtime execution
* Streaming pipeline
* Offline dataset generation

## Benefits

* Single responsibility
* Independent testing
* Easy benchmarking
* Clear data flow

---

# 2. Strategy Pattern

## Why?

Multiple implementations should be interchangeable without modifying the runtime.

The runtime should depend only on an interface.

Example:

```
Buffer
├── RingBuffer
├── SharedMemoryBuffer
└── DequeBuffer
```

Similarly:

```
SignalSource
InferenceEngine
StorageBackend
WindowGenerator
```

all expose a common interface while allowing multiple implementations.

## Used In

* Signal acquisition
* Buffer implementations
* Window generators
* Model runtimes
* Storage backends

## Benefits

* Extensibility
* Clean separation of concerns
* Minimal conditional logic
* Easier experimentation

---

# 3. Dependency Injection

## Why?

The runtime should never instantiate its own dependencies.

Instead, required components are provided externally.

Example:

```
Runtime(
    source=...,
    buffer=...,
    window=...,
    inference=...,
    storage=...
)
```

rather than

```
Runtime()

↓

buffer = RingBuffer(...)
```

## Benefits

* Easier testing
* Component replacement
* Configuration flexibility

---

# 4. Adapter Pattern

## Why?

External libraries expose different APIs.

Adapters convert external interfaces into NeuroStream-Edge interfaces.

Example:

```
BrainFlow
      │
      ▼
BrainFlowAdapter
      │
      ▼
SignalSource
```

The runtime interacts only with `SignalSource`.

## Planned Uses

* BrainFlow
* Lab Streaming Layer (LSL)
* MNE
* Future acquisition libraries

---

# 5. Factory Pattern

## Why?

Creating implementations should not require runtime logic.

Instead of:

```
if backend == "onnx":
```

use

```
InferenceFactory.create("onnx")
```

which returns the correct implementation.

## Planned Uses

* Inference engines
* Signal sources
* Storage backends

---

# 6. Observer Pattern

## Why?

Logging and benchmarking should not be coupled to runtime execution.

Instead, runtime events are published and consumed independently.

```
Runtime Event
      │
      ├── Logger
      ├── Metrics
      ├── Benchmark
      └── Dashboard
```

## Example Events

* Sample received
* Window generated
* Inference started
* Inference completed
* Latency measured
* Buffer overflow

## Benefits

* Separation of concerns
* Reusable monitoring
* Extensible instrumentation

---

# Design Decisions

## Composition over Inheritance

Components should be composed together.

Avoid deep inheritance hierarchies.

Preferred:

```
Runtime
 ├── Buffer
 ├── SignalSource
 ├── WindowGenerator
 └── InferenceEngine
```

Avoid:

```
EEGRuntime
ECGRuntime
EMGRuntime
```

---

## Interface First

Interfaces are designed before implementations.

The implementation should satisfy the interface—not define it.

---

## Model Agnostic

The runtime should never depend on a specific machine learning framework.

The inference interface should support any backend capable of accepting an input tensor and returning predictions.

Examples include:

* PyTorch
* TorchScript
* ONNX Runtime
* TensorRT (future)

---

## Signal Agnostic

Signal-specific logic belongs in the acquisition layer.

The runtime processes streams, not EEG or ECG specifically.

---

## Storage Independent

Storage is not part of inference.

The online runtime should operate independently of the storage backend.

Possible storage implementations include:

* NumPy Memmap
* Binary files
* HDF5
* Zarr (future)

---

# Architectural Principles

Every subsystem should satisfy the following principles:

* One responsibility per layer
* Interface-driven design
* Replaceable implementations
* Streaming-first architecture
* Minimal coupling
* Explicit data flow
* Observable execution
* Benchmarkable performance

---

# Architecture Summary

```
                    Runtime
                       │
      ┌────────────────┼────────────────┐
      ▼                ▼                ▼
SignalSource        Buffer      WindowGenerator
      │                │                │
      └────────────────┼────────────────┘
                       ▼
                Inference Engine
                       │
                 Model Backend

────────────────────────────────────────

Logger
Profiler
Benchmark
Dashboard

      ▲
      │
  Runtime Events
```

---

# Guiding Principle

Every design decision should answer one question:

> **Does this make the runtime more modular, replaceable, and easier to reason about?**

If the answer is **no**, the design should be reconsidered before implementation.

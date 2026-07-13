# Acquisition Layer

> **Interface:** [`SignalSource`](../../neurostream/acquisition/base.py)
> **Package:** `neurostream.acquisition`
> **Patterns:** [Strategy](../architecture/design_pattern.md#2-strategy-pattern), [Adapter](../architecture/design_pattern.md#4-adapter-pattern)

## Role

The acquisition layer is the **entry point** of the pipeline. It produces a
continuous stream of multi-channel samples from a sensor (or a simulator) and
hands them to the runtime. All signal-specific logic — EEG, ECG, EMG, PPG —
lives entirely within concrete sources or their adapters; the runtime itself is
**signal-agnostic**.

```text
Sensor / Simulator ──▶ SignalSource.read() ──▶ (n_samples, n_channels) array
```

## Interface

Every source implements the abstract [`SignalSource`](../../neurostream/acquisition/base.py)
contract:

| Member | Kind | Description |
|--------|------|-------------|
| `sample_rate` | property | Sampling rate in Hz |
| `n_channels` | property | Channels produced per sample |
| `is_running` | property | `True` while actively acquiring |
| `start()` | method | Begin acquiring data |
| `stop()` | method | Stop and release hardware resources |
| `read(n_samples=None)` | method | Pull up to `n_samples` as `(n_read, n_channels)` |
| `__enter__` / `__exit__` | protocol | Context-manager start/stop |

`read()` is a **pull** API: the runtime calls it repeatedly on its own schedule,
decoupling producer and consumer timing.

## Implementations

### `SimulatedSignalSource`

A deterministic, noise-injected synthetic generator — the default backend for
examples, benchmarks, and tests. It requires no hardware.

- Generates per-channel sinusoids (`amplitude * sin(2π f t)`) plus optional
  Gaussian noise.
- Maintains an internal sample counter so successive `read()` calls produce a
  **continuous, non-repeating** waveform.
- `frequencies` may be a scalar (all channels) or per-channel; `None` assigns
  increasing frequencies (1 Hz, 2 Hz, …).
- A `seed` makes the noise reproducible.

```python
from neurostream import SimulatedSignalSource

source = SimulatedSignalSource(
    sample_rate=250.0, n_channels=8, noise_std=0.1, seed=42
)
source.start()
chunk = source.read(250)          # (250, 8) continuous waveform
source.stop()
```

### Hardware adapters

External SDKs are wrapped via the **Adapter pattern** so they satisfy
`SignalSource`. Their backing libraries are imported **lazily** — the core
package imports cleanly even when the optional dependency is absent, raising a
clear `ImportError` with install instructions on first use.

- [`BrainFlowAdapter`](../../neurostream/acquisition/adapters/brainflow.py) — wraps the
  [BrainFlow](https://brainflow.org/) SDK (`pip install neurostream-edge[brainflow]`).
  Transposes BrainFlow's channel-major layout to the `(samples, channels)`
  convention.
- [`LSLAdapter`](../../neurostream/acquisition/adapters/lsl.py) — wraps
  [pylsl](https://github.com/labstreaminglayer/liblsl-Python)
  (`pip install neurostream-edge[lsl]`), resolving a stream by name or type.

```python
from neurostream.acquisition.adapters import BrainFlowAdapter, LSLAdapter

source = BrainFlowAdapter(board_id=0, serial_port="/dev/ttyUSB0", n_channels=8)
# source = LSLAdapter(stream_type="EEG")

with source:                     # starts/stops acquisition
    data = source.read(100)
```

## Writing a custom source

Subclass `SignalSource` and implement the abstract members. The runtime will
accept it unchanged:

```python
from neurostream.acquisition.base import SignalSource

class MyDevice(SignalSource):
    @property
    def sample_rate(self): return 500.0
    @property
    def n_channels(self): return 4
    @property
    def is_running(self): return self._running
    def start(self): ...
    def stop(self): ...
    def read(self, n_samples=None): ...
```

## Design notes

- The runtime depends only on `SignalSource`, so swapping a simulator for real
  hardware requires **no runtime changes** (Dependency Injection).
- Sources are not required to be thread-safe; the runtime drives them from a
  single acquisition thread.

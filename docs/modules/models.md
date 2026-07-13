# Models Layer

> **Interface:** [`InferenceEngine`](../../neurostream/models/base.py)
> **Package:** `neurostream.models`
> **Patterns:** [Strategy](../architecture/design_pattern.md#2-strategy-pattern), [Factory](../architecture/design_pattern.md#5-factory-pattern)

## Role

The models layer wraps machine-learning frameworks behind a common
[`InferenceEngine`](../../neurostream/models/base.py) interface so the runtime is
**model-agnostic**. An engine accepts an input tensor (a window of biosignal
data) and returns a prediction. The interface is deliberately minimal so it can
wrap any backend capable of accepting an input tensor and returning predictions.

```text
WindowGenerator ──▶ InferenceEngine.predict(window) ──▶ prediction
```

## Interface

Every engine implements the abstract [`InferenceEngine`](../../neurostream/models/base.py)
contract:

| Member | Kind | Description |
|--------|------|-------------|
| `is_loaded` | property | `True` when a model is loaded and ready |
| `load(path=None)` | method | Load a model artifact (may be a no-op for dummy engines) |
| `predict(x)` | method | Run inference on input `x`, return model output |
| `__call__(x)` | protocol | Alias for `predict(x)` |

`predict()` accepts a window of shape `(window_size, n_channels)`; engines that
need a batch dimension add one internally.

## Implementations

### `DummyInferenceEngine`

A zero-dependency engine for testing the full pipeline without a real model. It
returns a deterministic pseudo-prediction derived from per-channel mean and
standard deviation of the input, projected to `n_outputs` via a fixed linear
hash and `tanh`. No optional dependency required.

```python
from neurostream import DummyInferenceEngine
engine = DummyInferenceEngine(n_outputs=3)
out = engine.predict(window)   # shape (3,)
```

### `ONNXInferenceEngine`

Wraps [ONNX Runtime](https://onnxruntime.ai/) (`pip install neurostream-edge[onnx]`).
The `onnxruntime` import is lazy. The input tensor name is auto-detected from
the session if not supplied.

```python
from neurostream import ONNXInferenceEngine
engine = ONNXInferenceEngine(model_path="model.onnx")
engine.predict(window)
```

### `TorchScriptInferenceEngine`

Wraps `torch.jit` (`pip install neurostream-edge[torch]`). Loads a TorchScript
`.pt` file, switches to eval mode, runs under `torch.no_grad()`, and converts
the result back to NumPy. The `torch` import is lazy.

```python
from neurostream import TorchScriptInferenceEngine
engine = TorchScriptInferenceEngine(model_path="model.pt")
engine.predict(window)
```

## Factory

Engines are created through [`InferenceFactory`](../../neurostream/models/factory.py)
so the runtime contains **no** `if backend == "onnx"` branching. The factory
holds a name → class registry:

| Name(s) | Class |
|---------|-------|
| `dummy` | `DummyInferenceEngine` |
| `onnx`, `onnxruntime` | `ONNXInferenceEngine` |
| `torch`, `torchscript` | `TorchScriptInferenceEngine` |

```python
from neurostream import InferenceFactory

engine = InferenceFactory.create("onnx", model_path="model.onnx")
print(InferenceFactory.available())   # sorted list of registered names
```

### Registering a custom engine

```python
from neurostream import InferenceFactory, InferenceEngine
import numpy as np

class MyEngine(InferenceEngine):
    def load(self, path=None): ...
    def predict(self, x): return np.zeros(2)

InferenceFactory.register("myengine", MyEngine)
engine = InferenceFactory.create("myengine")
```

## Design notes

- Optional ML dependencies are imported **lazily** inside `load()`/`predict()`,
  so the core package imports cleanly without them and raises a clear
  `ImportError` (with install instructions) only on first use.
- The runtime never references a concrete engine class — it depends only on
  `InferenceEngine`, satisfying the project's "Model Agnostic" principle.
- Future backends (TensorRT, TFLite) can be added by implementing the interface
  and registering with the factory.

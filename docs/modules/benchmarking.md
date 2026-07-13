# Benchmarking Layer

> **Package:** `neurostream.benchmarking`
> **Patterns:** supports the project's "observable and benchmarkable by design" principle

## Role

The benchmarking layer measures the throughput and latency of individual
components **in isolation**, and characterises end-to-end latency with
percentile statistics. This lets you quantify engineering trade-offs (e.g. ring
buffer vs deque buffer) without running the full runtime.

```text
Component ──▶ benchmark_*() ──▶ BenchmarkResult (throughput, percentiles)
Callable  ──▶ LatencyProfiler ──▶ LatencyReport (mean, p50, p95, p99)
```

## Component benchmarks

Three functions measure per-call timing over many iterations (with a warmup
phase to amortise cold-start costs):

| Function | Measures | Units |
|----------|----------|-------|
| `benchmark_buffer(buffer, batch_size, iterations, warmup)` | `Buffer.write()` throughput | ops/s, per-write time |
| `benchmark_inference(engine, window, iterations, warmup)` | `InferenceEngine.predict()` latency | per-call time |
| `benchmark_windowing(generator, iterations, warmup)` | `WindowGenerator.next()` latency | per-call time |

Each returns a [`BenchmarkResult`](../../neurostream/benchmarking/benchmark.py).

```python
import neurostream as ns

buf = ns.RingBuffer(4096, 8)
result = ns.benchmark_buffer(buf, batch_size=1, iterations=50000)
print(result.summary())
# {'name': 'buffer_write(RingBuffer)', 'iterations': 50000,
#  'total_time_s': ..., 'mean_time_s': ..., 'throughput_ops': ...,
#  'p50_s': ..., 'p95_s': ..., 'p99_s': ...}
```

Compare implementations directly:

```python
for cls in (ns.RingBuffer, ns.DequeBuffer):
    r = ns.benchmark_buffer(cls(4096, 8), iterations=50000)
    print(f"{cls.__name__:14s} {r.throughput:>12.0f} ops/s  p99={r.p99*1e6:.2f} us")
```

Run the bundled comparison:

```bash
python examples/benchmark_buffers.py
```

### `BenchmarkResult`

| Property | Description |
|----------|-------------|
| `iterations` | Number of timed calls |
| `total_time` | Total wall-clock time (s) |
| `mean_time` | Mean per-call time (s) |
| `throughput` | Operations per second |
| `p50` / `p95` / `p99` | Per-call latency percentiles (s) |
| `summary()` | All metrics as a dict |

## Latency characterisation

### `LatencyProfiler`

A context-manager/measurement helper that records per-invocation latency of a
callable. Useful for characterising any stage, not just the pre-built
benchmarks.

```python
from neurostream import LatencyProfiler

lp = LatencyProfiler("my_stage")
for _ in range(100):
    with lp:
        do_work()
print(lp.report.summary())
```

`measure(func, iterations, warmup)` runs a callable repeatedly and records
latency in one call.

### `LatencyReport`

A statistical summary of a latency sample set (seconds):

| Property | Description |
|----------|-------------|
| `count` | Number of samples |
| `mean` / `std` / `min` / `max` | Distribution statistics |
| `percentile(pct)` | Arbitrary percentile |
| `summary()` | Dict with `mean_s`, `std_s`, `min_s`, `max_s`, `p50_s`, `p95_s`, `p99_s` |

## Design notes

- Benchmarks use `time.perf_counter()` for high-resolution, monotonic timing.
- Warmup iterations are excluded from the recorded timings to avoid cold-start
  bias (e.g. lazy imports, first-touch allocation).
- Because each component is measured through its interface, benchmarks are
  implementation-agnostic — the same `benchmark_buffer` works for any `Buffer`.
- For runtime-level latency, attach a [`Profiler`](observability.md#profiler)
  observer to the event bus instead.

# Row Major — KernelBench

**Row Major** is an independent GPU kernel lab on consumer Blackwell. This repo is the machine-graded testbed: it checks whether an autonomous agent can write LLM inference kernels that are correct on every shape and faster than strong PyTorch baselines.

- Hardware target: **NVIDIA RTX 5060 Ti 16 GB** (sm_120, CUDA 13.5)
- Framework: PyTorch CUDA (`torch 2.14.1+cu130` in `.venv`)
- Site: `site/index.html` (deployed at the lab domain)

## Quick start

```powershell
cd rowmajor
.\.venv\Scripts\python.exe -m bench.run --candidate bench.candidates.baseline --quick
# or full run:
.\.venv\Scripts\python.exe -m bench.run --candidate bench.candidates.baseline --out results/baseline.json
```

The runner prints per-shape correctness, baseline vs candidate milliseconds, speedup, achieved GB/s, % of measured copy bandwidth, TFLOP/s (when relevant), and writes `results/scoreboard*.json`.

There is also a working Triton example (two starter kernels) to prove the custom-kernel path on sm_120:

```powershell
.\.venv\Scripts\python.exe -m bench.run --tasks swiglu,rmsnorm --candidate bench.candidates.example_triton --quick
```

## Baseline readings (RTX 5060 Ti 16 GB, quick run)

Measured device copy bandwidth: ~372 GB/s. PyTorch baselines leave real headroom:

| task | baseline bandwidth | % copy BW |
|---|---|---|
| `rmsnorm` | ~380 GB/s | ~102% |
| `rope` | 61-70 GB/s | ~16-19% |
| `swiglu` | ~232 GB/s | ~62% |
| `softmax` | 328-351 GB/s | ~88-94% |
| `decode_attention` | 31-67 GB/s | ~8-18% |
| `int8_gemv` | 33-40 GB/s | ~9-11% |

The example Triton `swiglu` kernel already passes all five shapes at ~1.77x geomean (390 GB/s, ~105% copy BW).

## Write a candidate

Create a module (e.g. `bench/candidates/agent.py`) exposing:

```python
from bench.spec import TASKS

KERNELS = {
    "rmsnorm": my_rmsnorm,
    "rope": my_rope,
    # ...
}
```

Any task you omit falls back to the PyTorch baseline. A candidate function takes the same inputs as the task reference in `bench/spec.py` and must return a tensor with the task's `output_dtype` on the same device.

## Tasks

| task | shapes | dtype | notes |
|---|---|---|---|
| `rmsnorm` | 5 | fp16 I/O, fp32 math | last-dim reduction + weight |
| `rope` | 4 | fp16 I/O, fp32 cos/sin | half-split rotation |
| `swiglu` | 5 | fp16 | fused SiLU(gate) * up |
| `softmax` | 4 | fp16 | large-vocab rows |
| `decode_attention` | 4 | fp16 | GQA decode, long KV cache |
| `int8_gemv` | 6 | fp16 A, int8 W | per-row scales, decode shapes |

## Scoring

- **Correctness gate:** every shape must be finite, correctly shaped, correct dtype, and inside `atol`/`rtol` against the float32 PyTorch reference. Any failed shape fails the task.
- **Task speedup:** geometric mean of `baseline_ms / candidate_ms` across the task's shapes.
- **Bandwidth:** minimum bytes moved divided by candidate latency, as % of measured device copy bandwidth.
- **Overall:** geometric mean of passing task speedups + count of tasks passed.

Timing uses CUDA events with a 256 MB L2 flush before each timed call and a median over repeated launches. See `bench/harness.py`.

## Layout

```
bench/
  spec.py        # tasks, references, PyTorch baselines, byte/FLOP models
  harness.py     # correctness gate, do_bench, score()
  run.py         # CLI
  candidates/
    baseline.py  # PyTorch baseline (score = 1.0x)
results/         # scoreboards
site/            # one-page lab site
```

## License

MIT

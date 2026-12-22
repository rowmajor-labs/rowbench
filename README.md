# Row Major — RowBench

[![ci](https://github.com/rowmajor-labs/rowbench/actions/workflows/ci.yml/badge.svg)](https://github.com/rowmajor-labs/rowbench/actions/workflows/ci.yml)

**Row Major** is an independent GPU kernel lab on consumer Blackwell. This repo is RowBench, the machine-graded range: it checks whether an autonomous agent can write LLM inference kernels that are correct on every shape and faster than strong PyTorch baselines.

- **Technical Report 001:** [`docs/technical-report-001.md`](docs/technical-report-001.md) (published at https://rowmajor.dev/research.html)
- **Raw baseline scoreboard:** [`results/baseline.json`](results/baseline.json)

- Hardware target: **NVIDIA RTX 5060 Ti 16 GB** (sm_120, CUDA 13.5)
- Framework: PyTorch CUDA (`torch 2.14.1+cu130` in `.venv`)
- Source: **https://github.com/rowmajor-labs/rowbench**
- Site: **https://rowmajor.dev** (`site/index.html`)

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

Strong baselines: fused PyTorch `rms_norm`, PyTorch CUDA `softmax`, `torch.compile`-fused `rope`/`swiglu`, SDPA with GQA, and `torch.compile` dequant + cuBLAS for `int8_gemv`. Measured device copy bandwidth: ~395 GB/s. Headroom that remains:

| task | strong baseline | baseline bandwidth | % copy BW |
|---|---|---|---|
| `rmsnorm` | PyTorch fused rms_norm | 377-388 GB/s | 95-98% |
| `rope` | torch.compile fused | 331-338 GB/s | 84-85% |
| `swiglu` | torch.compile fused | 391-392 GB/s | 99% |
| `softmax` | PyTorch CUDA softmax | 329-362 GB/s | 83-92% |
| `decode_attention` | SDPA + GQA | 31-67 GB/s | 8-17% |
| `int8_gemv` | torch.compile dequant + cuBLAS | 75-78 GB/s | 19-20% |

The example Triton `swiglu` kernel passes all five shapes at ~1.02x vs the compiled baseline (about 395-404 GB/s, ~101-104% copy BW); the `rmsnorm` example is ~1.00x. The starter examples show the interface works — the hard headroom is in GQA decode attention and W8A16 GEMV (5-12x to roofline).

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

Timing uses CUDA events with a 256 MB L2 flush before each call, interleaved baseline/candidate order, and best-of-N (minimum) over repeated launches to filter OS/WDDM scheduling jitter. See `bench/harness.py`.

## Layout

```
bench/
  spec.py        # tasks, references, strong PyTorch baselines, byte/FLOP models
  harness.py     # correctness gate, do_bench, score()
  run.py         # CLI
  candidates/
    baseline.py  # strong PyTorch baseline (score = 1.0x)
results/         # scoreboards
site/            # one-page lab site
```

## Docs & metadata

- [Technical Report 001](docs/technical-report-001.md)
- [Contributing](CONTRIBUTING.md)
- [Security / safety boundary cases](SECURITY.md)
- [Citation metadata](CITATION.cff)

## License

MIT

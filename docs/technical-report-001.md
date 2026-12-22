# RowBench Technical Report 001

## Strong-baseline headroom for LLM inference kernels on consumer Blackwell (sm_120)

**Row Major — independent GPU kernel lab**  
**Date:** 2026-12-22 · **Version:** 0.1 · **Code:** [github.com/rowmajor-labs/rowbench](https://github.com/rowmajor-labs/rowbench)

---

## Abstract

We introduce **RowBench**, a machine-graded range for autonomous GPU kernel engineering on consumer Blackwell. The starter suite contains six LLM inference kernels across 28 shape points: RMSNorm, RoPE, fused SwiGLU, softmax, GQA single-token decode attention, and W8A16 int8 GEMV. Every candidate kernel is compiled, checked against a float32 reference implementation, and timed against strong PyTorch baselines with CUDA events, L2 flushes, and best-of-N sampling.

On a 16 GB NVIDIA RTX 5060 Ti (sm_120, CUDA 13.5), strong baselines already saturate copy bandwidth on four kernels (RMSNorm 94.5–129.7% of measured copy bandwidth, RoPE 82.6–86.8%, SwiGLU 97.3–99.1%, softmax 81.5–93.3%). Two kernels remain far from the roofline: **GQA decode attention reaches 8.4–16.7%** and **W8A16 GEMV reaches 18.5–19.3%** of measured copy bandwidth — a **5–12× gap** that is the target for persistent kernel-optimization agents.

---

## 1. Motivation

Consumer Blackwell (sm_120) is a fresh inference target with little public kernel-tuning knowledge compared with datacenter Hopper/Blackwell parts. On a $429 16 GB RTX 5060 Ti, LLM decode is memory-bandwidth bound: the questions that matter are coalescing, shared-memory layout, register pressure, warp scheduling, async copy, and shape-generalizing launch configuration.

A single optimized kernel is a demo. The open capability question is whether a frontier agent can run a **multi-day persistent loop** — profile, hypothesize, rewrite, verify, benchmark, keep or revert — and compound verified gains across a suite without regressions. RowBench exists to give that loop a clean, adversarial, fully automatic range.

OpenAI reports that GPT-6.3 Astra's persistent mode scores **76.5%** on KernelGen 1P and **48.4%** on FrontierCode-AA 2.0, and that GPT-Ada delivered kernel gains including **>30% throughput** for GPT-6.3 Astra in Codex. RowBench measures whether that capability transfers to a fresh consumer architecture, a strong-baseline setting, and a multi-day loop.

---

## 2. Harness

| Component | Implementation |
|---|---|
| Tasks | 6 kernels, 28 shape points (`bench/spec.py`) |
| Correctness | float32 PyTorch reference; per-task `atol`/`rtol`; shape, dtype, finiteness checks; all shapes must pass |
| Timing | CUDA events; 256 MB L2 flush before every call; interleaved baseline/candidate order; best-of-N minimum |
| Copy bandwidth | 512 MB read+write copy loop after GPU clock warm-up; best-of-N |
| Baselines | PyTorch fused `rms_norm`; PyTorch CUDA softmax; `torch.compile` dynamic fused RoPE and SwiGLU; SDPA with GQA; `torch.compile` dequant + cuBLAS for W8A16 |
| Scoring | correctness pass rate; geometric-mean speedup vs baseline; achieved GB/s and % of measured copy bandwidth; TFLOP/s where relevant; regression count |
| Interface | candidate module exposes `KERNELS = {task_name: callable}`; supports Triton and CUDA C++ extension hooks |

**Environment:** NVIDIA GeForce RTX 5060 Ti, 16 GB (15.93 GB reported), compute capability 12.0, 36 SMs, 2.57 GHz SM clock; Windows 11; Python 3.12.10; PyTorch 2.14.1+cu130; CUDA runtime 13.0; Triton 3.9.0; nvcc/CUDA toolkit 13.5.

**Timing calibration:** running the baseline against itself yields an overall geometric-mean speedup of **1.0034×** across the 6 tasks (task geomeans 0.9862–1.0267), confirming that sub-percent comparisons are not dominated by timer or scheduling noise.

---

## 3. Results

Measured device copy bandwidth: **403.2 GB/s**.

| Task | Strong baseline | Bandwidth (GB/s) | % of copy BW | Headroom |
|---|---|---|---|---|
| `rmsnorm` | PyTorch fused `rms_norm` | 381.1–522.8 | 94.5–129.7% | saturated |
| `rope` | `torch.compile` dynamic fused | 333.0–349.9 | 82.6–86.8% | modest |
| `swiglu` | `torch.compile` dynamic fused | 392.4–399.6 | 97.3–99.1% | saturated |
| `softmax` | PyTorch CUDA softmax | 328.7–376.2 | 81.5–93.3% | modest |
| `decode_attention` | SDPA + GQA | 33.8–67.4 | **8.4–16.7%** | **6–12×** |
| `int8_gemv` | `torch.compile` dequant + cuBLAS | 74.6–77.9 | **18.5–19.3%** | **5×** |

![Baseline bandwidth utilization on RTX 5060 Ti](baseline-bandwidth.svg)

Ranges are min–max across each task's shape sweep. Raw output: [`results/baseline.json`](../results/baseline.json).

### Working Triton check

A starter Triton implementation of SwiGLU passes all five shape points at **1.024×** geometric-mean speedup over the compiled baseline (about 395–404 GB/s, ~101–104% of measured copy bandwidth); the starter RMSNorm Triton kernel passes at **1.002×**. These examples validate the candidate interface; they are not tuned submissions.

---

## 4. Interpretation

- **Two hard targets dominate the headroom.** GQA decode attention and W8A16 GEMV sit at a fraction of device copy bandwidth even after `torch.compile` and SDPA. Closing them requires fused memory access, KV-cache mapping strategies, and dequantization schedules — not launch-config tweaks.
- **Strong baselines matter.** Against eager PyTorch, RoPE and SwiGLU look ~1.8× slower than compiled; against `torch.compile`, they are already near bandwidth saturation. RowBench uses the compiled / fused baselines so gains must be real.
- **Shape generalization is part of the task.** The long-cache GQA shape (`B=1, Hq=64, Hkv=8, S=32768, D=128`) drops to 8.4% copy BW even as shorter shapes reach ~17%. A kernel that wins one shape and fails another does not pass.
- **This report measures headroom, not candidate speedups.** No agent-submitted CUDA/Triton kernels have been scored yet; the next milestone is a 5-day persistent run against these gates.

---

## 5. Next milestones

1. **Five-day persistent kernel-engineering run** on RowBench with GPT-Ada (subject to Voyager access): all six kernels, 28 shapes, no human kernel edits, keep only verified gains.
2. **Held-out kernel specs** not in the starter suite, graded by the same correctness and timing gates.
3. **End-to-end local decode target:** wire winning kernels into a 7B-class decode runner on the RTX 5060 Ti and report tokens/sec alongside microbenchmarks.
4. **Structured failure corpus for OpenAI:** persistent-mode traces, numerical mismatches, compile/launch errors, autotuner data, and safety-boundary cases (OOB writes, races, non-deterministic atomics, deadlocks, tolerance-gaming kernels).

---

## 6. Reproduce

```powershell
git clone https://github.com/rowmajor-labs/rowbench.git
cd rowbench
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install triton-windows numpy
.\.venv\Scripts\python.exe -m bench.run --candidate bench.candidates.baseline --out results/baseline.json
```

---

## 7. Limitations

One GPU (RTX 5060 Ti 16 GB), one software stack, six microbenchmarks, 28 shape points. Copy bandwidth is a device-specific reference, not a theoretical peak. Baseline self-check variance is ~±2.7% per task. End-to-end tokens/sec is future work.

---

## Contact

**Row Major** — independent GPU kernel lab  
founder@rowmajor.dev · research@rowmajor.dev · [rowmajor.dev](https://rowmajor.dev)

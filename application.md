# OpenAI Voyager interest form — Row Major

- **First name / Last name:** (Jake enters)
- **Work email:** founder@rowmajor.dev (pending domain registration; alt: founder@rowmajor.com / founder@rowmajor.dev)
- **Area of focus:** Software Engineering and Coding
- **Company size:** 1-50
- **Company name:** Row Major
- **Title:** Founder

## Hardest technical challenge (must be <= 2000 chars)

Row Major is building KernelBench, an open, machine-graded testbed for autonomous GPU kernel engineering on consumer Blackwell (RTX 5060 Ti 16 GB, sm_120, CUDA 13.5). The starter suite covers LLM inference kernels - RMSNorm, RoPE, fused SwiGLU, softmax, GQA decode attention, W8A16 int8 GEMV - each with a float32 reference, randomized/edge shapes, strict tolerances and CUDA-event timing across a shape sweep. Every candidate kernel is correctness-gated and scored against PyTorch baselines and measured device copy bandwidth.

The hard problem is the multi-day persistent optimization loop: an agent profiles a kernel, forms a performance hypothesis (coalescing, shared memory, register pressure, warp scheduling, async copy, launch config, autotuning), writes CUDA/Triton, debugs numerical mismatches or race conditions, and keeps only changes that pass every shape and beat the baseline. Then it moves on and compounds gains without regressing earlier work. Our baseline sweep already shows real headroom: PyTorch runs RoPE and GQA decode attention at ~17% of measured copy bandwidth and W8A16 GEMV at ~10%. GPT-6.3 Astra's persistent mode scores 76.5% on KernelGen 1P and 48.4% on FrontierCode-AA 2.0, so hard kernel/code tasks still fail a quarter to half the time; on sm_120, where public tuning knowledge is thin, architecture-specific codegen, shape generalization and long-horizon regression control are harder. GPT-Ada's kernel results (including +30% throughput for GPT-6.3 Astra in Codex) are the capability we want to measure.

Evaluation is 100% automatic: correctness pass rate, geometric-mean speedup vs PyTorch baselines, % of measured bandwidth and TFLOP/s, regression count. In return we will send OpenAI structured failure logs: multi-day reasoning and optimization traces, numerical mismatches, compile/launch failures, autotuner search data, and safety-boundary cases (out-of-bounds writes, race conditions and non-deterministic atomics, deadlocks, tolerance-gaming kernels).

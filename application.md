# OpenAI Voyager interest form — Row Major

- **First name / Last name:** (Jake enters in the form)
- **Work email:** founder@rowmajor.dev
- **Area of focus:** Software Engineering and Coding
- **Company size:** 1-50
- **Company name:** Row Major
- **Title:** Founder

## Hardest technical challenge (<= 2000 chars)

Row Major is building an open-source kernel library for local LLM inference on consumer Blackwell. Goal: make a 7B-class model decode materially faster on a $429 RTX 5060 Ti (sm_120, 16 GB, CUDA 13.5) - a fresh architecture with thin public tuning data where memory bandwidth, not FLOPs, is the wall. Our machine-graded range RowBench compiles CUDA/Triton kernels, checks every shape against a float32 reference, times with CUDA events + L2 flushes, and scores correctness, geomean speedup vs strong baselines (torch.compile-fused ops, fused PyTorch, SDPA, cuBLAS), and % of measured copy bandwidth. Suite: RMSNorm, RoPE, SwiGLU, softmax, GQA decode attention and W8A16 GEMV across 28 shape points. First sweep: GQA decode attention reaches only 8-17% of measured copy bandwidth and W8A16 GEMV ~19% - 5-12x off the roofline.

The hardest challenge is a five-day persistent kernel-engineering loop with no human edits: profile, hypothesize (coalescing, shared memory, registers, warp specialization, async copy, launch config, autotuning), write CUDA/Triton, isolate numerical mismatches and race conditions, and keep only changes that pass every shape and beat the strong baseline without regressing earlier kernels. GPT-6.3 Astra's persistent mode scores 76.5% on KernelGen 1P and 48.4% on FrontierCode-AA 2.0 - hard kernel/code tasks still fail a quarter to half the time; on sm_120, architecture-specific codegen, register/VRAM limits, shape generalization and long-horizon regression control are harder still. GPT-Ada's kernel results (including +30% throughput for GPT-6.3 Astra in Codex) are the capability we want to push to the roofline.

Scoring is automatic. We'll send OpenAI the kernels, profiles and a structured failure corpus from live multi-day runs: persistent-mode traces, numerical mismatches, compile/launch errors, autotuner data, and safety-boundary cases (out-of-bounds writes, races and non-deterministic atomics, deadlocks, tolerance-gaming kernels).

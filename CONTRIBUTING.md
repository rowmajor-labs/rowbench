# Contributing to RowBench

RowBench is an open, machine-graded range for LLM inference kernels on consumer Blackwell (sm_120).

## Adding or improving a kernel

1. Fork the repo and create a branch.
2. Add your kernel(s) to a new candidate module, e.g. `bench/candidates/yourname.py`:
   ```python
   from bench.spec import TASKS
   KERNELS = {**{k: t.baseline for k, t in TASKS.items()}, "decode_attention": my_kernel}
   ```
3. Run the harness on your GPU and paste the scoreboard path/summary in the PR:
   ```powershell
   python -m bench.run --candidate bench.candidates.yourname --out results/yourname.json
   ```
4. A task counts only if every shape passes the float32-reference tolerance and is faster than the strong baseline.

## Reporting a new task or shape

Open an issue with: kernel signature, reference math, shape sweep, byte/FLOP model, and why it matters for local inference on sm_120.

## Ground rules

- No hard-coded outputs or shape-specific shortcuts that fail generalization.
- No tolerance-gaming kernels that compute less math.
- Keep the harness dependency-light and reproducible.

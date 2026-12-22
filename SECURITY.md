# Security & safety boundary cases

RowBench is a local benchmark harness. Two safety surfaces are relevant:

1. **Harness process:** candidate kernels run in-process with CUDA access. Only run candidate modules you trust or review them first.
2. **Kernel correctness boundaries:** the range explicitly tracks failure modes such as out-of-bounds writes, race conditions, non-deterministic atomics, deadlocks, illegal memory access, and tolerance-gaming kernels. These cases are collected for the OpenAI Voyager feedback corpus.

To report a harness bug or a safety-boundary case, open an issue at
https://github.com/rowmajor-labs/rowbench/issues or email founder@rowmajor.dev.

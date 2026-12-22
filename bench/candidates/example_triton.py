"""Example candidate: two Triton kernels to prove the custom-kernel path on sm_120.

This is a starter example, not a tuned submission. Run:
    python -m bench.run --tasks swiglu,rmsnorm --candidate bench.candidates.example_triton --quick
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..spec import TASKS


@triton.jit
def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask).to(tl.float32)
    s = g / (1.0 + tl.exp(-g))
    tl.store(out_ptr + offs, (s * u).to(tl.float16), mask=mask)


def swiglu_triton(gate, up):
    gate = gate.contiguous()
    up = up.contiguous()
    out = torch.empty_like(gate)
    n = gate.numel()
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _swiglu_kernel[grid](gate, up, out, n, BLOCK=BLOCK, num_warps=8)
    return out


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    tl.store(out_ptr + row * N + cols, (x * rstd * w).to(tl.float16), mask=mask)


def rmsnorm_triton(x, w, eps=1e-5):
    x = x.contiguous()
    w = w.contiguous()
    M, N = x.shape
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(N)
    _rmsnorm_kernel[(M,)](x, w, out, N, eps, BLOCK=BLOCK, num_warps=8)
    return out


KERNELS = {
    **{name: task.baseline for name, task in TASKS.items()},
    "swiglu": swiglu_triton,
    "rmsnorm": rmsnorm_triton,
}

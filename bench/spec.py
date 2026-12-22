"""Row Major / RowBench — task specifications.

Each task defines:
  * input shapes (a sweep, not one cherry-picked shape)
  * a float32 reference for correctness
  * a PyTorch baseline for speed comparison
  * bytes moved / FLOPs (for roofline reporting)

A candidate kernel is any callable with the same signature as the baseline
that returns a tensor of the task's output_dtype on the same device.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch


@dataclass(frozen=True)
class Task:
    name: str
    description: str
    input_dtype: torch.dtype
    output_dtype: torch.dtype
    atol: float
    rtol: float
    shapes: list[dict[str, int]]
    make_inputs: Callable[[dict[str, int], torch.device], tuple[torch.Tensor, ...]]
    reference: Callable[..., torch.Tensor]
    baseline: Callable[..., torch.Tensor]
    bytes_moved: Callable[[dict[str, int]], int]
    flops: Callable[[dict[str, int]], int] | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    baseline_label: str = "PyTorch eager"


# ---------------------------------------------------------------------------
# input generators
# ---------------------------------------------------------------------------

def _randn(shape, device, dtype=torch.float16, scale=1.0, seed=0):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return (torch.randn(shape, generator=g, device=device, dtype=torch.float32) * scale).to(dtype)


def _rmsnorm_inputs(s: dict[str, int], device):
    x = _randn((s["M"], s["N"]), device, torch.float16, 1.0, 11)
    w = (1.0 + 0.25 * torch.randn((s["N"],), generator=torch.Generator(device=device).manual_seed(12),
                                   device=device, dtype=torch.float32)).to(torch.float16)
    return x, w


def _rope_inputs(s: dict[str, int], device):
    B, H, S, D = s["B"], s["H"], s["S"], s["D"]
    x = _randn((B, H, S, D), device, torch.float16, 1.0, 21)
    # deterministic trig table, float32 like a real RoPE cache
    pos = torch.arange(S, device=device, dtype=torch.float32).unsqueeze(1)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
    freqs = pos * inv_freq.unsqueeze(0)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().contiguous()
    sin = emb.sin().contiguous()
    return x, cos, sin


def _swiglu_inputs(s: dict[str, int], device):
    gate = _randn((s["M"], s["N"]), device, torch.float16, 1.5, 31)
    up = _randn((s["M"], s["N"]), device, torch.float16, 1.5, 32)
    return gate, up


def _softmax_inputs(s: dict[str, int], device):
    x = _randn((s["R"], s["C"]), device, torch.float16, 2.0, 41)
    return (x,)


def _attention_inputs(s: dict[str, int], device):
    B, Hq, Hkv, S, D = s["B"], s["Hq"], s["Hkv"], s["S"], s["D"]
    q = _randn((B, Hq, 1, D), device, torch.float16, 1.0, 51)
    k = _randn((B, Hkv, S, D), device, torch.float16, 1.0, 52)
    v = _randn((B, Hkv, S, D), device, torch.float16, 1.0, 53)
    return q, k, v


def _int8_gemv_inputs(s: dict[str, int], device):
    M, N, K = s["M"], s["N"], s["K"]
    x = _randn((M, K), device, torch.float16, 0.5, 61)
    g = torch.Generator(device=device).manual_seed(62)
    w = torch.randint(-127, 128, (N, K), generator=g, device=device, dtype=torch.int8)
    scale = (torch.rand((N,), generator=torch.Generator(device=device).manual_seed(63),
                        device=device, dtype=torch.float32) * 0.01 + 0.001).to(torch.float16)
    return x, w, scale


# ---------------------------------------------------------------------------
# float32 references (ground truth)
# ---------------------------------------------------------------------------

def rmsnorm_ref(x, w, eps=1e-5):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_ref(x, cos, sin):
    xf = x.float()
    return xf * cos.float() + _rotate_half(xf) * sin.float()


def swiglu_ref(gate, up):
    return torch.nn.functional.silu(gate.float()) * up.float()


def softmax_ref(x):
    return torch.softmax(x.float(), dim=-1)


def decode_attention_ref(q, k, v):
    B, Hq, _, D = q.shape
    Hkv = k.shape[1]
    groups = Hq // Hkv
    qf = q.float()
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) / (D ** 0.5)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf)


def int8_gemv_ref(x, w, scale):
    wf = w.float() * scale.float().unsqueeze(1)
    return x.float() @ wf.t()


# ---------------------------------------------------------------------------
# PyTorch baselines (speed reference)
# ---------------------------------------------------------------------------

def _torch_compile(fn):
    """Compile strong PyTorch baselines once, dynamically across shapes."""
    try:
        return torch.compile(fn, dynamic=True)
    except Exception:
        return fn


def rmsnorm_baseline(x, w, eps=1e-5):
    # CUDA fused RMSNorm kernel in PyTorch (strong library baseline).
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps)


def _rope_baseline_eager(x, cos, sin):
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return x * c + _rotate_half(x) * s


rope_baseline = _torch_compile(_rope_baseline_eager)


def _swiglu_baseline_eager(gate, up):
    return (torch.nn.functional.silu(gate) * up).to(torch.float16)


swiglu_baseline = _torch_compile(_swiglu_baseline_eager)


def softmax_baseline(x):
    # PyTorch's optimized CUDA softmax (strong library baseline).
    return torch.softmax(x, dim=-1)


def decode_attention_baseline(q, k, v):
    # SDPA (FlashAttention / memory-efficient CUDA kernels where selected).
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def _int8_gemv_baseline_eager(x, w, scale):
    wd = w.to(x.dtype) * scale.unsqueeze(1)
    return x @ wd.t()


# Inductor fuses the dequant and dispatches the matmul to cuBLAS.
int8_gemv_baseline = _torch_compile(_int8_gemv_baseline_eager)


# ---------------------------------------------------------------------------
# byte and FLOP models (minimum traffic / useful math)
# ---------------------------------------------------------------------------

def _bytes_rmsnorm(s):
    return s["M"] * s["N"] * 2 * 2 + s["N"] * 2


def _bytes_rope(s):
    B, H, S, D = s["B"], s["H"], s["S"], s["D"]
    return B * H * S * D * 2 * 2 + S * D * 4 * 2


def _bytes_swiglu(s):
    return s["M"] * s["N"] * 2 * 3


def _bytes_softmax(s):
    return s["R"] * s["C"] * 2 * 2


def _bytes_attention(s):
    B, Hq, Hkv, S, D = s["B"], s["Hq"], s["Hkv"], s["S"], s["D"]
    return B * Hkv * S * D * 2 * 2 + B * Hq * D * 2 * 2


def _bytes_int8_gemv(s):
    M, N, K = s["M"], s["N"], s["K"]
    return N * K + N * 2 + M * K * 2 + M * N * 2


def _flops_attention(s):
    B, Hq, S, D = s["B"], s["Hq"], s["S"], s["D"]
    return 4 * B * Hq * S * D


def _flops_int8_gemv(s):
    return 2 * s["M"] * s["N"] * s["K"]


# ---------------------------------------------------------------------------
# task registry
# ---------------------------------------------------------------------------

TASKS: dict[str, Task] = {
    "rmsnorm": Task(
        name="rmsnorm",
        description="RMSNorm over the last dim (fp16 in/out, fp32 weights math).",
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        atol=2e-2,
        rtol=2e-2,
        shapes=[
            {"M": 8192, "N": 4096},
            {"M": 16384, "N": 2048},
            {"M": 4096, "N": 8192},
            {"M": 2048, "N": 7168},
            {"M": 32768, "N": 1024},
        ],
        make_inputs=_rmsnorm_inputs,
        reference=rmsnorm_ref,
        baseline=rmsnorm_baseline,
        bytes_moved=_bytes_rmsnorm,
        tags=("memory-bound", "norm"),
        baseline_label="PyTorch fused rms_norm (CUDA)",
    ),
    "rope": Task(
        name="rope",
        description="Rotary position embedding, half-split convention, fp32 cos/sin cache.",
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        atol=5e-3,
        rtol=5e-3,
        shapes=[
            {"B": 4, "H": 32, "S": 4096, "D": 128},
            {"B": 8, "H": 32, "S": 2048, "D": 128},
            {"B": 1, "H": 32, "S": 8192, "D": 128},
            {"B": 8, "H": 16, "S": 4096, "D": 64},
        ],
        make_inputs=_rope_inputs,
        reference=rope_ref,
        baseline=rope_baseline,
        bytes_moved=_bytes_rope,
        tags=("memory-bound", "position"),
        baseline_label="torch.compile dynamic (fused)",
    ),
    "swiglu": Task(
        name="swiglu",
        description="Fused SiLU(gate) * up elementwise MLP activation.",
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        atol=3e-2,
        rtol=2e-2,
        shapes=[
            {"M": 8192, "N": 8192},
            {"M": 4096, "N": 16384},
            {"M": 16384, "N": 4096},
            {"M": 2048, "N": 28672},
            {"M": 32768, "N": 2048},
        ],
        make_inputs=_swiglu_inputs,
        reference=swiglu_ref,
        baseline=swiglu_baseline,
        bytes_moved=_bytes_swiglu,
        tags=("memory-bound", "mlp"),
        baseline_label="torch.compile dynamic (fused)",
    ),
    "softmax": Task(
        name="softmax",
        description="Row-wise softmax over large vocab / logit matrices.",
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        atol=3e-3,
        rtol=3e-3,
        shapes=[
            {"R": 4096, "C": 32000},
            {"R": 8192, "C": 8192},
            {"R": 32768, "C": 2048},
            {"R": 512, "C": 152064},
        ],
        make_inputs=_softmax_inputs,
        reference=softmax_ref,
        baseline=softmax_baseline,
        bytes_moved=_bytes_softmax,
        tags=("memory-bound", "reduction"),
        baseline_label="PyTorch CUDA softmax",
    ),
    "decode_attention": Task(
        name="decode_attention",
        description="GQA single-token decode attention (Q: B,Hq,1,D; K/V: B,Hkv,S,D).",
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        atol=3e-2,
        rtol=3e-2,
        shapes=[
            {"B": 8, "Hq": 32, "Hkv": 8, "S": 2048, "D": 128},
            {"B": 4, "Hq": 32, "Hkv": 8, "S": 8192, "D": 128},
            {"B": 2, "Hq": 32, "Hkv": 8, "S": 16384, "D": 128},
            {"B": 1, "Hq": 64, "Hkv": 8, "S": 32768, "D": 128},
        ],
        make_inputs=_attention_inputs,
        reference=decode_attention_ref,
        baseline=decode_attention_baseline,
        bytes_moved=_bytes_attention,
        flops=_flops_attention,
        tags=("memory-bound", "attention"),
        baseline_label="SDPA + GQA (CUDA)",
    ),
    "int8_gemv": Task(
        name="int8_gemv",
        description="W8A16 linear: fp16 activations x int8 weights with per-row scales (decode shapes).",
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        atol=4e-2,
        rtol=3e-2,
        shapes=[
            {"M": 1, "N": 8192, "K": 4096},
            {"M": 4, "N": 8192, "K": 4096},
            {"M": 32, "N": 8192, "K": 4096},
            {"M": 128, "N": 8192, "K": 4096},
            {"M": 8, "N": 28672, "K": 4096},
            {"M": 8, "N": 4096, "K": 14336},
        ],
        make_inputs=_int8_gemv_inputs,
        reference=int8_gemv_ref,
        baseline=int8_gemv_baseline,
        bytes_moved=_bytes_int8_gemv,
        flops=_flops_int8_gemv,
        tags=("memory-bound", "quantized", "gemm"),
        baseline_label="torch.compile dequant + cuBLAS",
    ),
}


def shape_label(task: Task, shape: dict[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in shape.items())

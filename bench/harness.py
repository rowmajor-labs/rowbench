"""Row Major RowBench — correctness + performance harness."""
from __future__ import annotations

import importlib
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from .spec import TASKS, shape_label

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def gpu_metadata() -> dict:
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        meta.update(
            gpu=p.name,
            capability=f"{p.major}.{p.minor}",
            vram_gb=round(p.total_memory / 1024**3, 2),
            multi_processor_count=p.multi_processor_count,
            sm_clock_ghz=getattr(p, "clock_rate", 0) / 1e6 if getattr(p, "clock_rate", 0) else None,
        )
    return meta


def _warm_gpu(device: torch.device) -> None:
    """Bring GPU clocks up before measuring copy bandwidth / baselines."""
    a = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    for _ in range(8):
        a = a @ a
    torch.cuda.synchronize(device)


def measure_device_bandwidth(device: torch.device, nbytes: int = 256 * 1024 * 1024) -> float:
    """Measure a simple device-to-device copy bandwidth in GB/s (read + write)."""
    _warm_gpu(device)
    n = nbytes // 2  # fp16 elements
    a = torch.empty(n, device=device, dtype=torch.float16)
    b = torch.empty(n, device=device, dtype=torch.float16)
    a.normal_()
    for _ in range(10):
        b.copy_(a)
    torch.cuda.synchronize(device)
    times = []
    for _ in range(40):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        b.copy_(a)
        e.record()
        torch.cuda.synchronize(device)
        times.append(s.elapsed_time(e))
    best_ms = min(times)
    return (nbytes * 2) / (best_ms / 1000) / 1e9  # bytes read + written


def do_bench_pair(fn_base: Callable[[], torch.Tensor], fn_cand: Callable[[], torch.Tensor],
                  warmup: int = 15, rep: int = 40, flush: bool = True,
                  device: torch.device | None = None) -> tuple[float, float]:
    """Interleaved best-of-N timing of baseline vs candidate (ms), with L2 flush.

    Alternating order removes clock/ramp bias between the two measurements;
    minimum filters OS/WDDM scheduling jitter (same-function pairs agree ~1.00x).
    """
    device = device or torch.device("cuda")
    cache = torch.empty(int(256e6 // 4), dtype=torch.int32, device=device) if flush else None
    for _ in range(warmup):
        fn_base()
        fn_cand()
    torch.cuda.synchronize(device)
    t_base, t_cand = [], []
    for i in range(rep):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        for which in order:
            if cache is not None:
                cache.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            (fn_base if which == 0 else fn_cand)()
            end.record()
            torch.cuda.synchronize(device)
            ms = start.elapsed_time(end)
            (t_base if which == 0 else t_cand).append(ms)
    return min(t_base), min(t_cand)


# Backwards-compatible single-function timer.
def do_bench(fn: Callable[[], torch.Tensor], warmup: int = 15, rep: int = 40,
             flush: bool = True, device: torch.device | None = None) -> float:
    base_ms, _ = do_bench_pair(fn, fn, warmup=warmup, rep=rep, flush=flush, device=device)
    return base_ms


def run_correctness(task, fn, shape, device) -> dict:
    inputs = task.make_inputs(shape, device)
    try:
        with torch.no_grad():
            ref = task.reference(*inputs)
            out = fn(*inputs)
        if not torch.is_tensor(out):
            return {"ok": False, "error": f"candidate returned {type(out).__name__}, not Tensor"}
        if out.shape != ref.shape:
            return {"ok": False, "error": f"shape {tuple(out.shape)} != {tuple(ref.shape)}"}
        if out.dtype != task.output_dtype:
            return {"ok": False, "error": f"dtype {out.dtype} != {task.output_dtype}"}
        of = out.float()
        rf = ref.float()
        if not torch.isfinite(of).all():
            return {"ok": False, "error": "non-finite output"}
        abs_err = (of - rf).abs()
        denom = rf.abs().clamp_min(1e-6)
        ok = bool(torch.allclose(of, rf, atol=task.atol, rtol=task.rtol))
        return {
            "ok": ok,
            "max_abs_err": float(abs_err.max().item()),
            "max_rel_err": float((abs_err / denom).max().item()),
            "error": None if ok else "tolerance exceeded",
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def load_kernels(module_path: str | None) -> dict[str, Callable]:
    """Load a candidate module that exposes KERNELS = {task_name: callable}."""
    if not module_path:
        module_path = "bench.candidates.baseline"
    modname, _, attr = module_path.partition(":")
    mod = importlib.import_module(modname)
    kernels = getattr(mod, attr or "KERNELS")
    return dict(kernels)


def score(module_path: str | None = None, tasks: list[str] | None = None,
          quick: bool = False, device_str: str = "cuda", out: str | None = None) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this Python environment")
    device = torch.device(device_str)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    kernels = load_kernels(module_path)
    selected = tasks or list(TASKS)
    warmup, rep = (5, 12) if quick else (15, 40)
    bw = measure_device_bandwidth(device)
    report = {
        "meta": gpu_metadata() | {"device_bandwidth_gbs": round(bw, 1)},
        "candidate_module": module_path or "bench.candidates.baseline",
        "quick": quick,
        "tasks": {},
    }

    print(f"GPU: {report['meta'].get('gpu')} | torch {torch.__version__} | cuda {torch.version.cuda} | copy BW {bw:.1f} GB/s")
    print(f"candidate: {report['candidate_module']} | quick={quick}\n")

    all_speedups = []
    for tname in selected:
        task = TASKS[tname]
        fn = kernels.get(tname, task.baseline)
        rows = []
        task_speedups = []
        print(f"== {tname}: {task.description} [baseline: {task.baseline_label}]")
        for shape in task.shapes:
            label = shape_label(task, shape)
            corr = run_correctness(task, fn, shape, device)
            nbytes = task.bytes_moved(shape)
            flops = task.flops(shape) if task.flops else None
            if not corr["ok"]:
                row = {"shape": label, "correct": False, "error": corr["error"], "bytes": nbytes}
                rows.append(row)
                print(f"   FAIL  {label:<36} {corr['error']}")
                continue
            inputs = task.make_inputs(shape, device)
            with torch.no_grad():
                base_ms, cand_ms = do_bench_pair(
                    lambda: task.baseline(*inputs), lambda: fn(*inputs),
                    warmup=warmup, rep=rep, device=device,
                )
            speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
            task_speedups.append(speedup)
            row = {
                "shape": label,
                "correct": True,
                "max_abs_err": corr["max_abs_err"],
                "max_rel_err": corr["max_rel_err"],
                "baseline_ms": round(base_ms, 5),
                "candidate_ms": round(cand_ms, 5),
                "speedup": round(speedup, 4),
                "bandwidth_gbs": round(nbytes / (cand_ms / 1000) / 1e9, 1),
                "pct_of_copy_bw": round(100 * (nbytes / (cand_ms / 1000) / 1e9) / bw, 1),
                "tflops": round(flops / (cand_ms / 1000) / 1e12, 3) if flops else None,
            }
            rows.append(row)
            print(f"   ok    {label:<36} base {base_ms:8.4f} ms  cand {cand_ms:8.4f} ms  x{speedup:5.2f}  "
                  f"{row['bandwidth_gbs']:6.1f} GB/s ({row['pct_of_copy_bw']:4.1f}% BW)")
        task_ok = len(task_speedups) == len(task.shapes) and bool(task_speedups)
        gmean = math.exp(sum(math.log(x) for x in task_speedups) / len(task_speedups)) if task_ok else None
        if gmean:
            all_speedups.append(gmean)
        report["tasks"][tname] = {
            "description": task.description,
            "baseline_label": task.baseline_label,
            "passed": task_ok,
            "speedup_geomean": round(gmean, 4) if gmean else None,
            "rows": rows,
        }
        print(f"   -> task score: {'x%.3f geomean' % gmean if gmean else 'FAILED'}\n")

    overall = math.exp(sum(math.log(x) for x in all_speedups) / len(all_speedups)) if all_speedups else None
    report["overall"] = {
        "tasks_passed": len(all_speedups),
        "tasks_total": len(selected),
        "speedup_geomean": round(overall, 4) if overall else None,
    }
    print(f"OVERALL: {len(all_speedups)}/{len(selected)} tasks passed | geomean speedup "
          f"{'x%.3f' % overall if overall else 'n/a'}")

    RESULTS.mkdir(exist_ok=True)
    out_path = Path(out) if out else RESULTS / f"scoreboard_{int(time.time())}.json"
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return report

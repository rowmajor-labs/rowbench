"""CLI: python -m bench.run [--candidate module[:KERNELS]] [--tasks a,b] [--quick] [--out path]"""
from __future__ import annotations

import argparse

from .harness import score


def main() -> None:
    ap = argparse.ArgumentParser(description="Row Major KernelBench runner")
    ap.add_argument("--candidate", default="bench.candidates.baseline",
                    help="module[:attr] exposing KERNELS={task: fn}; default: PyTorch baseline")
    ap.add_argument("--tasks", default="", help="comma-separated subset of tasks (default: all)")
    ap.add_argument("--quick", action="store_true", help="fewer warmup/benchmark reps")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="output JSON path (default: results/scoreboard_<ts>.json)")
    args = ap.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    score(args.candidate, tasks=tasks, quick=args.quick, device_str=args.device, out=args.out)


if __name__ == "__main__":
    main()

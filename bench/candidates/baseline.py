"""Starting candidate: pure PyTorch baseline (score = 1.0x by construction).

Replace/extend this module (or point --candidate at another module) with
CUDA/Triton kernels exposing KERNELS = {task_name: callable}.
"""
from __future__ import annotations

from ..spec import TASKS

KERNELS = {name: task.baseline for name, task in TASKS.items()}

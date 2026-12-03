"""Training helpers shared by the stage scripts."""

from __future__ import annotations

import math
import os
import sys

from torch.optim.lr_scheduler import LambdaLR


def cosine_with_warmup(optim, *, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float):
    """Linear warm-up to base_lr, then cosine decay to min_lr. Stepped once per iteration."""
    total_steps = max(1, total_steps)
    min_mult = min_lr / base_lr if base_lr > 0 else 0.0

    def lr_mult(step):
        s = float(max(0, min(step, total_steps)))
        if warmup_steps > 0 and s < warmup_steps:
            return s / warmup_steps
        if total_steps <= warmup_steps:
            return 1.0
        t = (s - warmup_steps) / (total_steps - warmup_steps)
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * t))

    return LambdaLR(optim, lr_mult)


class _Tee:
    def __init__(self, *writers):
        self._writers = writers

    def write(self, data):
        for w in self._writers:
            w.write(data)
        return len(data)

    def flush(self):
        for w in self._writers:
            w.flush()


def setup_log(log_dir: str, run_tag: str) -> str:
    """Mirror stdout/stderr into <log_dir>/<run_tag>.log."""
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{run_tag}.log")
    f = open(path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"[info] logging to {path}")
    return path


def progress(it, **kw):
    """tqdm on the real console only, so progress bars don't flood the log file."""
    try:
        from tqdm import tqdm
        return tqdm(it, file=sys.__stdout__, dynamic_ncols=True, leave=True, **kw)
    except ImportError:
        return it

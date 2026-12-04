"""
Learning-rate schedule of MVtrainer.train_LCL (config "lr_schedule"). No torch dependency: the
trainer sets the learning rate of every parameter group to lr_at(...) before each optimizer step,
so the schedule is a pure function of the global batch index. That makes it trivially resumable
(no scheduler state to save).

    "lr_schedule": {"name": "cosine", "warmup_epochs": 1, "min_lr": 1e-6,
                    "warmup_start_factor": 0.01}

name                 "cosine" (default), "linear" or "constant"
warmup_epochs        linear warm-up from warmup_start_factor * lr to lr over this many epochs
                     (may be fractional; 0 = none)
min_lr               learning rate at the end of the last epoch (cosine/linear)
warmup_start_factor  first warm-up learning rate as a fraction of lr (default 0.01)

lr is the optimizer's configured learning rate ("optimizer.kwargs.lr"). Without "lr_schedule"
the learning rate stays constant, as before.
"""

import math

SCHEDULES = ("cosine", "linear", "constant")


def parse_lr_schedule(cfg):
    """Validated copy of the "lr_schedule" block, or None."""
    if not cfg:
        return None
    out = {
        "name": str(cfg.get("name", "cosine")).lower(),
        "warmup_epochs": float(cfg.get("warmup_epochs", 0.0)),
        "min_lr": float(cfg.get("min_lr", 0.0)),
        "warmup_start_factor": float(cfg.get("warmup_start_factor", 0.01)),
    }
    if out["name"] not in SCHEDULES:
        raise ValueError(f"lr_schedule.name must be one of {SCHEDULES}, got {out['name']!r}")
    if out["warmup_epochs"] < 0 or not 0 < out["warmup_start_factor"] <= 1:
        raise ValueError(f"lr_schedule: invalid warm-up settings {cfg!r}")
    return out


def lr_at(step: int, steps_per_epoch: int, epochs: int, base_lr: float, sched: dict) -> float:
    """Learning rate for global batch index `step` (0-based) of a run of `epochs` epochs."""
    total = max(1, int(steps_per_epoch) * int(epochs))
    warm = int(round(sched["warmup_epochs"] * steps_per_epoch))
    if warm > 0 and step < warm:
        f0 = sched["warmup_start_factor"]
        return base_lr * (f0 + (1.0 - f0) * step / warm)
    if sched["name"] == "constant":
        return base_lr
    t = min(1.0, max(0.0, (step - warm) / max(1, total - 1 - warm)))
    lo = min(sched["min_lr"], base_lr)
    if sched["name"] == "linear":
        return base_lr + (lo - base_lr) * t
    return lo + 0.5 * (base_lr - lo) * (1.0 + math.cos(math.pi * t))

"""
Optional per-target output transform (config key "target_transform").

    "target_transform": {"trueLepE": "log", "trueE": "log"}

For a target listed with "log", the network output column is the predicted log-energy,
y = log(E / GeV), and the physical prediction is E = exp(y). This keeps predictions positive
and, combined with the "masked log absolute error" loss, makes the training objective the median
of log(E_true) at given inputs, i.e. median(E_pred / E_true) = 1 (no MAPE-type low bias).

The dataset targets are NOT transformed: they stay in GeV. Only the loss and the conversion of
network outputs to physical units (validation, eval, inference, TorchScript export) know about
the transform. Any code that turns network outputs into energies must call to_physical(); a
model trained with a log transform gives log-energies otherwise.

Targets not listed (or listed as "none") are untouched. Without the key nothing changes.
"""

from typing import List

import numpy as np

VALID_TRANSFORMS = ("none", "log")
LOG_LOSSES = ("masked log absolute error", "masked log huber")


def log_target_columns(config: dict) -> List[int]:
    """Indices (in config["target"] order) of the targets whose output is a log-energy."""
    tcfg = config.get("target_transform", {}) or {}
    targets = list(config.get("target", []))
    for name, kind in tcfg.items():
        if kind not in VALID_TRANSFORMS:
            raise ValueError(f"target_transform[{name!r}] = {kind!r}; expected one of {VALID_TRANSFORMS}")
        if name not in targets:
            raise ValueError(f"target_transform names {name!r}, which is not in config['target'] {targets}")
    return [j for j, name in enumerate(targets) if tcfg.get(name, "none") == "log"]


def check_loss_consistency(config: dict) -> None:
    """A log-transformed target must use a log loss and vice versa (LCL loss config).
    Raises ValueError on a mismatch, which would otherwise train silently on the wrong scale."""
    names = (config.get("loss", {}).get("kwargs", {}) or {}).get("base_loss_names")
    if names is None:
        return
    log_cols = set(log_target_columns(config))
    targets = list(config.get("target", []))
    for j, loss_name in enumerate(names):
        is_log_loss = loss_name in LOG_LOSSES
        tname = targets[j] if j < len(targets) else f"#{j}"
        if is_log_loss and j not in log_cols:
            raise ValueError(
                f"loss {loss_name!r} for target {tname!r} expects a log-energy output; "
                f'add "target_transform": {{"{tname}": "log"}}'
            )
        if j in log_cols and not is_log_loss:
            raise ValueError(
                f"target {tname!r} has target_transform 'log' but loss {loss_name!r}; "
                f"use one of {LOG_LOSSES}"
            )


def to_physical(out, config: dict):
    """Network output -> physical units: exp() on the log-transformed columns.
    Works on numpy arrays and torch tensors of shape (n, n_targets); returns a new object
    (the input is not modified). Identity when there is no log-transformed target."""
    cols = log_target_columns(config)
    if not cols:
        return out
    if isinstance(out, np.ndarray):
        res = out.copy()
        res[:, cols] = np.exp(res[:, cols])
        return res
    import torch  # local import: keeps this module usable without torch

    res = out.clone()
    res[:, cols] = torch.exp(res[:, cols])
    return res

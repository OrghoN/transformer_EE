"""
Optional log transform of heavy-tailed inputs (config key "log_inputs").

    "log_inputs": {"names": ["calE", "shwCalE", "png.calE", ...], "eps": 0.001}

Each listed vector or scalar input x is replaced by log(max(x, 0) + eps) BEFORE the training
statistics (mean, std) are computed and the inputs are standardised. Energy-like inputs span
several decades; with a plain z-score, all low-energy events end up in a narrow band near
-mean/std. In log space they are spread out, which is where the magnetic-moment signal lives.

eps (GeV for energies) sets the floor: zero-energy entries map to log(eps). The transform is
applied wherever raw inputs enter the model: the numpy and pandas datasets (training and
Predictor inference) and the TorchScript export with normalisation. Augmentation noise on a
log input is applied as the additive shift log(1 + delta) (see dataloader/noise/noise.py).

Without the key nothing changes.
"""

from typing import List

import numpy as np

DEFAULT_EPS = 1e-3


def log_input_names(config: dict) -> List[str]:
    """Names of the inputs to log-transform; validated against config vector/scalar lists."""
    cfg = config.get("log_inputs") or {}
    names = list(cfg.get("names", []))
    known = set(config.get("vector", [])) | set(config.get("scalar", []))
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"log_inputs names not among the vector/scalar inputs: {unknown}")
    return names


def log_input_eps(config: dict) -> float:
    eps = float((config.get("log_inputs") or {}).get("eps", DEFAULT_EPS))
    if not eps > 0:
        raise ValueError(f"log_inputs.eps must be > 0, got {eps}")
    return eps


def log_transform(x, eps: float):
    """log(max(x, 0) + eps) for numpy arrays or scalars (float output)."""
    return np.log(np.maximum(np.asarray(x, dtype=np.float64), 0.0) + eps)


def apply_log_inputs_to_arrays(arrays: dict, config: dict) -> List[str]:
    """In place on the numpy-path arrays (vec_values, scalars) of np_reader. Returns the
    transformed names. Must run before train_statistics()."""
    names = set(log_input_names(config))
    if not names:
        return []
    eps = log_input_eps(config)
    done = []
    for key, kind in (("vec_values", "vector"), ("scalars", "scalar")):
        for j, name in enumerate(arrays["names"][kind]):
            if name in names:
                col = arrays[key][:, j]
                arrays[key][:, j] = log_transform(col, eps).astype(arrays[key].dtype)
                done.append(name)
    print(f"log_inputs: log(max(x,0)+{eps:g}) applied to {done}")
    return done

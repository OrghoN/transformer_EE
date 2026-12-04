"""
Optional event selection of the training/validation/test samples (config "event_selection").
numpy only (no torch), so it can be tested anywhere.

    "event_selection": {
        "all":   {"shwCalE": [0.0, 2.0]},
        "train": {"trueLepE": [0.0, 1e9]}
    }

Each entry is column -> [lo, hi]: keep events with lo <= value < hi (NaN never passes). Several
columns in one block are ANDed.

  all    applies to train, valid AND test. It defines the domain of the model, so it must use
         quantities that also exist in data (reco quantities: inputs or reco eval columns).
         A target column here raises an error. Every user of the model must apply the same cut:
         the model is only valid inside it (Predictor warns when it is fed events outside).
  train  applies to the training rows only and may use truth, e.g. drop the events without a
         true electron (trueLepE = -0.5 placeholder), which give no gradient with a masked loss
         anyway. Validation and test keep them, because they are part of the analysis sample.

A column can be a scalar input, a target or an "eval_columns" entry (per-event values; the
per-prong vector inputs cannot be cut on). The cut uses the raw values, before log_inputs and
normalisation.
"""

from typing import Dict, Iterable, Optional, Tuple

import numpy as np

_BLOCKS = ("all", "train")


def _check_cuts(block: str, cuts) -> Dict[str, Tuple[float, float]]:
    if not isinstance(cuts, dict):
        raise ValueError(f"event_selection.{block} must be a dict column -> [lo, hi], got {cuts!r}")
    out = {}
    for col, rng in cuts.items():
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
            raise ValueError(f"event_selection.{block}.{col}: expected [lo, hi], got {rng!r}")
        lo, hi = float(rng[0]), float(rng[1])
        if not lo < hi:
            raise ValueError(f"event_selection.{block}.{col}: lo must be < hi, got {rng!r}")
        out[col] = (lo, hi)
    return out


def parse_event_selection(config: dict) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """The validated "event_selection" block ({} when absent)."""
    sel = config.get("event_selection") or {}
    unknown = set(sel) - set(_BLOCKS)
    if unknown:
        raise ValueError(f"event_selection: unknown block(s) {sorted(unknown)}; allowed: {_BLOCKS}")
    parsed = {b: _check_cuts(b, sel[b]) for b in _BLOCKS if sel.get(b)}
    targets = set(config.get("target", []))
    truth_in_all = targets & set(parsed.get("all", {}))
    if truth_in_all:
        raise ValueError(
            f"event_selection.all cuts on target column(s) {sorted(truth_in_all)}: 'all' defines the "
            "model's domain and must be applicable to data; put truth cuts in 'train'"
        )
    return parsed


def _column(arrays: dict, name: str) -> np.ndarray:
    """Per-event raw values of a scalar, target or extra (eval) column of np_reader arrays."""
    names = arrays["names"]
    for group, key in (("scalar", "scalars"), ("target", "targets"), ("extra", "extra")):
        if name in names[group]:
            return arrays[key][:, names[group].index(name)]
    raise KeyError(
        f"event_selection: column {name!r} is not a scalar input, target or eval column "
        f"(scalar {names['scalar']}, target {names['target']}, eval {names['extra']})"
    )


def cut_mask(values_by_col, cuts: Dict[str, Tuple[float, float]], n: int) -> np.ndarray:
    """AND of lo <= values_by_col(col) < hi over the cuts; NaN fails."""
    keep = np.ones(n, dtype=bool)
    for col, (lo, hi) in cuts.items():
        v = np.asarray(values_by_col(col), dtype=np.float64)
        with np.errstate(invalid="ignore"):
            keep &= (v >= lo) & (v < hi)
    return keep


def apply_event_selection(arrays: dict, config: dict, train_rows: np.ndarray,
                          valid_rows: np.ndarray, test_rows: np.ndarray,
                          verbose: bool = True):
    """Filter the three row-index arrays with the config "event_selection" (no-op when absent).
    Returns (train_rows, valid_rows, test_rows). Prints the kept fraction per split."""
    sel = parse_event_selection(config)
    if not sel:
        return train_rows, valid_rows, test_rows

    def mask_for(rows, cuts):
        return cut_mask(lambda c: _column(arrays, c)[rows], cuts, len(rows))

    out = {"train": train_rows, "valid": valid_rows, "test": test_rows}
    if verbose:
        print("event_selection:", {b: {c: list(r) for c, r in cuts.items()} for b, cuts in sel.items()})
    for split, rows in list(out.items()):
        n0 = len(rows)
        if "all" in sel:
            rows = rows[mask_for(rows, sel["all"])]
        n1 = len(rows)
        if split == "train" and "train" in sel:
            rows = rows[mask_for(rows, sel["train"])]
        out[split] = rows
        if verbose:
            frac = lambda a, b: f"{100.0 * a / b:.1f} %" if b else "n/a"   # noqa: E731
            msg = f"  {split:5s}: {n0:,} -> {n1:,} after 'all' ({frac(n1, n0)})"
            if split == "train" and "train" in sel:
                msg += f" -> {len(rows):,} after 'train' ({frac(len(rows), n0)} of the split)"
            print(msg)
    if len(out["train"]) == 0:
        raise ValueError("event_selection removed every training event")
    return out["train"], out["valid"], out["test"]


def outside_selection_fraction(columns: dict, config: dict, n: Optional[int] = None) -> Optional[dict]:
    """For inference. columns: name -> per-event values (e.g. a pandas DataFrame). Returns
    {"n": number of events, "n_outside": events failing event_selection.all, "missing": [cut
    columns not in columns]}, or None when the model has no 'all' selection."""
    cuts = parse_event_selection(config).get("all")
    if not cuts:
        return None
    present = [c for c in cuts if c in columns]
    missing = [c for c in cuts if c not in columns]
    if n is None:
        n = len(columns[present[0]]) if present else 0
    keep = cut_mask(lambda c: columns[c], {c: cuts[c] for c in present}, n)
    return {"n": int(n), "n_outside": int((~keep).sum()), "missing": missing, "cuts": cuts}


def warn_outside_selection(columns, config: dict, what: str = "input") -> None:
    """Print a warning if events of `columns` fall outside the model's event_selection.all."""
    info = outside_selection_fraction(columns, config)
    if info is None:
        return
    cut_txt = ", ".join(f"{lo:g} <= {c} < {hi:g}" for c, (lo, hi) in info["cuts"].items())
    if info["missing"]:
        print(f"[WARN] model trained only on events with {cut_txt}; cannot check {what}: "
              f"column(s) {info['missing']} missing")
    if info["n_outside"]:
        print(f"[WARN] model trained only on events with {cut_txt}: {info['n_outside']:,} of "
              f"{info['n']:,} {what} events ({100.0 * info['n_outside'] / max(info['n'], 1):.1f} %) "
              "are outside; their predictions are extrapolations. Apply the same cut.")


def selection_columns(config: dict) -> Iterable[str]:
    """All columns event_selection needs (for checks that they are read)."""
    sel = parse_event_selection(config)
    return sorted({c for cuts in sel.values() for c in cuts})

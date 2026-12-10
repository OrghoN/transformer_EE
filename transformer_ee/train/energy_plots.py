# ------------------------- energy_plots.py ------------------------
"""
Energy-dependent accuracy of the model compared with the standard NOvA reconstructed-energy
estimators. MVtrainer draws these once per epoch on the validation set and overwrites them each
time, the same way it handles loss.png and accuracy_<target>.png.

For one target (e.g. trueLepE) the validation events are binned in TRUE energy. In each bin and
for every estimator (the transformer and each standard estimator) we plot

    median percent error = 100 * median of (E_est - E_true) / E_true

as a 1D histogram (one step line per estimator). 0 % means that half the events in the bin are
over-estimated and half are under-estimated.

Each bin also carries an error bar spanning the interquartile range (IQR) of the percent error:
from the 25th to the 75th percentile. The bar is drawn around the median and is asymmetric when the
error distribution in the bin is skewed (e.g. a long under-estimation tail from missed energy).
It shows the event-by-event spread (half of the events lie inside it), NOT the statistical
uncertainty on the median. The markers of the different estimators are offset slightly in x
within each bin so that their bars do not overlap.

Three binnings are drawn per target:
    full  : the whole true-energy range of the validation set, 0 to max (coarse bins)
    lowE  : 0 to 1.5 GeV with finer bins, where the magnetic-moment signal lives
    focus : 0.2 to 1.5 GeV, same 0.05 GeV bins as lowE; drops the sub-threshold bins below
            0.2 GeV (regression toward the mean, +20-40 %) so the y-axis resolves the region the
            analysis uses (shower energy >= 0.3 GeV)

The drawing is separate from the binning (draw_energy_dependence), so a figure can be redrawn
from the binned numbers in energy_dependence.csv without the model or the data, in exactly the
same style: see plotting/energy_dependence_from_csv.py.

Standard estimators listed in the config "reco_calibration" (default: shwCalE) are drawn
calibrated, as est / k with one constant k (see DEFAULT_RECO_CALIBRATION), because the analysis
calibrates their ~+10 % offset away; the raw shwCalE would make the model look better than it
is. Their CSV estimator name is <column>_calib.

Only events with E_true > 0 and a finite value for every estimator are used, so all estimators
are compared on exactly the same events. The statistics are unweighted (natural spectrum).
"""

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt

# Standard estimators to compare against, per target. Only columns that are present in the
# config "eval_columns" are used. Override with the config key "reco_comparison".
DEFAULT_RECO_ESTIMATORS: Dict[str, List[str]] = {
    "trueLepE": ["nueRecoLepE", "shwCalE"],  # kEME_2024, and the analysis' leading-shower energy
    "trueE": ["nueRecoE"],                    # kNueEnergy2024
}

# NOvA colour convention: the line cycle of the collaboration style sheet
# (novasoft Utilities/novastyle.mplstyle), black first. Estimators are coloured by name, the same
# in every νMM figure (magMomentAnaMacros/nummfit_py/nummfit/plotstyle.py): the transformer red,
# shower calE blue, nueRecoLepE / nueRecoE green; anything else takes the rest of the cycle.
# The line style is a second encoding (by slot) so the curves stay distinguishable without colour.
NOVA_CYCLE = ["#000000", "#EE0000", "#0000EE", "#009E73", "#CC79A7", "#56B4E9", "#F0E442"]
_COLOURS = NOVA_CYCLE[4:] + NOVA_CYCLE[:1]       # fallbacks for estimators without a fixed colour
_LINESTYLES = ["-", "--", "-.", ":"]


def estimator_colour(name: str, slot: int = 0) -> str:
    """NOvA-cycle colour of an estimator, by name; slot picks a fallback for unknown names."""
    n = name.lower()
    if slot == 0 or n.startswith(("transformer", "n0", "pred")):
        return NOVA_CYCLE[1]
    if n.startswith("shwcale"):
        return NOVA_CYCLE[2]
    if n.startswith("nuereco"):
        return NOVA_CYCLE[3]
    return _COLOURS[slot % len(_COLOURS)]

MIN_EVENTS_PER_BIN = 20

IQR_LO_PCT = 25.0       # lower end of the error bar (percentile of the percent error)
IQR_HI_PCT = 75.0       # upper end of the error bar

N_BINS_FULL = 25        # bins over the full range [0, max true energy]
LOW_E_MAX_GEV = 1.5     # upper edge of the low-energy plot
LOW_E_BIN_GEV = 0.05    # bin width of the low-energy plot (30 bins)
FOCUS_E_MIN_GEV = 0.2   # lower edge of the focus plot
FOCUS_E_MAX_GEV = 1.5   # upper edge of the focus plot (26 bins of LOW_E_BIN_GEV)
FOCUS_Y_CLIP_PCT = 40.0  # focus plot: IQR bars followed to +-40 % (medians always shown); cut bars end in a triangle

# Calibrated standard estimators. shwCalE reads a nearly constant ~+10 % high on the analysis
# selection; the analysis calibrates that away, so comparing the model with the raw shwCalE
# overstates the model's gain. The figures therefore show shwCalE / k instead of shwCalE, with
# one constant k per (target, estimator):
#     k = median over the 0.05 GeV bins in true 0.3-1.5 GeV of the per-bin median of est / true,
# on passAnaFull (all events if passAnaFull is not available). Dividing by a constant moves
# every percentile exactly, so the shape and the spread of the estimator are unchanged; only
# its offset is removed. Override with the config key "reco_calibration".
DEFAULT_RECO_CALIBRATION: Dict[str, object] = {"shwCalE": "auto"}
CALIB_RANGE_GEV = (0.3, 1.5)
CALIB_BIN_GEV = 0.05
CALIB_SUFFIX = "_calib"   # estimator name of the calibrated column in the CSV, e.g. shwCalE_calib


def full_range_bin_edges(true: np.ndarray, n_bins: int = N_BINS_FULL) -> np.ndarray:
    """n_bins linear bins from 0 to the largest positive true value (rounded up to 0.5 GeV)."""
    t = true[np.isfinite(true) & (true > 0)]
    hi = float(t.max()) if t.size else 1.0
    hi = max(0.5, np.ceil(hi / 0.5) * 0.5)
    return np.linspace(0.0, hi, n_bins + 1)


def low_energy_bin_edges(e_max: float = LOW_E_MAX_GEV, width: float = LOW_E_BIN_GEV) -> np.ndarray:
    """Linear bins of the given width from 0 to e_max GeV."""
    n_bins = int(round(e_max / width))
    return np.linspace(0.0, e_max, n_bins + 1)


def focus_bin_edges(e_min: float = FOCUS_E_MIN_GEV, e_max: float = FOCUS_E_MAX_GEV,
                    width: float = LOW_E_BIN_GEV) -> np.ndarray:
    """Linear bins of the given width from e_min to e_max GeV (0.2-1.5 GeV by default). With the
    defaults these are exactly the lowE bins above 0.2 GeV."""
    n_bins = int(round((e_max - e_min) / width))
    return np.linspace(e_min, e_max, n_bins + 1)


def binned_median_pct_error(true: np.ndarray, est: np.ndarray, edges: Sequence[float],
                            min_count: int = MIN_EVENTS_PER_BIN) -> Dict[str, np.ndarray]:
    """Per true-energy bin: number of events, and the 25th, 50th (median) and 75th percentiles
    of 100 * (est - true) / true. Bins with fewer than min_count events get NaN.
    Events outside the edges are ignored."""
    edges = np.asarray(edges, dtype=float)
    n_bins = len(edges) - 1
    med = np.full(n_bins, np.nan)
    q_lo = np.full(n_bins, np.nan)
    q_hi = np.full(n_bins, np.nan)
    idx = np.digitize(true, edges) - 1
    idx[true == edges[-1]] = n_bins - 1          # include the upper edge in the last bin
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = idx == b
        n = int(sel.sum())
        counts[b] = n
        if n >= min_count:
            pct = 100.0 * (est[sel] - true[sel]) / true[sel]
            q_lo[b], med[b], q_hi[b] = np.percentile(pct, [IQR_LO_PCT, 50.0, IQR_HI_PCT])
    return {"n": counts, "median_pct_err": med, "q25_pct_err": q_lo, "q75_pct_err": q_hi}


def calibration_factor_from_medians(median_pct_err: Sequence[float]) -> float:
    """k = median over bins of (1 + median percent error / 100), i.e. of the per-bin median
    response est / true. NaN bins are ignored; NaN if no bin is populated."""
    m = np.asarray(median_pct_err, dtype=float)
    m = m[np.isfinite(m)]
    return float(np.median(1.0 + m / 100.0)) if m.size else float("nan")


def calibration_factor(true: np.ndarray, est: np.ndarray, mask: Optional[np.ndarray] = None,
                       lo: float = CALIB_RANGE_GEV[0], hi: float = CALIB_RANGE_GEV[1],
                       width: float = CALIB_BIN_GEV, min_count: int = MIN_EVENTS_PER_BIN) -> float:
    """Calibration constant k of an estimator (see DEFAULT_RECO_CALIBRATION): the median over
    true-energy bins of width `width` in [lo, hi) of the per-bin median of est / true, using the
    events with mask & true > 0 & finite est. est / k is then calibrated."""
    true = np.asarray(true, dtype=float)
    est = np.asarray(est, dtype=float)
    sel = np.isfinite(true) & np.isfinite(est) & (true > 0)
    if mask is not None:
        sel &= np.asarray(mask, dtype=bool)
    n_bins = int(round((hi - lo) / width))
    edges = np.linspace(lo, lo + n_bins * width, n_bins + 1)
    res = binned_median_pct_error(true[sel], est[sel], edges, min_count)
    return calibration_factor_from_medians(res["median_pct_err"])


def calibrate_pct_err(pct_err, k: float):
    """Percent error of est / k from the percent error of est: (100 + q) / k - 100. Exact for
    medians and any other percentile, since dividing by k > 0 preserves the event order."""
    return (100.0 + np.asarray(pct_err, dtype=float)) / k - 100.0


def calibrated_label(column: str, k: float) -> str:
    """Legend text of a calibrated estimator."""
    return f"{column} / {k:.3f} (calibrated)"


def plot_energy_dependence(true: np.ndarray, estimators: Dict[str, np.ndarray],
                           selections: Dict[str, np.ndarray], edges: Sequence[float],
                           out_file: str, *, target: str, epoch: float, range_label: str,
                           min_count: int = MIN_EVENTS_PER_BIN,
                           y_clip: Optional[float] = None,
                           labels: Optional[Dict[str, str]] = None) -> List[Dict]:
    """
    Draw one figure for one target and one binning: a panel per event selection, each a 1D
    histogram of the median percent error vs true energy, one step line per estimator, with
    asymmetric error bars spanning the interquartile range (25th-75th percentile) in each bin.

    true        : true values of the target, shape (n,)
    estimators  : label -> estimated values, shape (n,); the first entry is the model
    selections  : label -> boolean mask, shape (n,), e.g. {"all validation": ..., "passAnaFull": ...}
    out_file    : path the figure is written to (overwritten every epoch)
    range_label : name of the binning, e.g. "full", "lowE" or "focus" (goes into the CSV rows)
    y_clip      : see draw_energy_dependence (None = axis fits every bar)
    labels      : estimator key -> legend text (default: the key)

    Returns the binned numbers as a list of rows (for a CSV).
    """
    edges = np.asarray(edges, dtype=float)
    good = np.isfinite(true) & (true > 0)
    for v in estimators.values():
        good &= np.isfinite(v)

    binned: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    n_in_range: Dict[str, int] = {}
    rows: List[Dict] = []
    for sel_name, sel_mask in selections.items():
        mask = good & sel_mask
        n_in_range[sel_name] = int((mask & (true >= edges[0]) & (true <= edges[-1])).sum())
        binned[sel_name] = {}
        for label, est in estimators.items():
            res = binned_median_pct_error(true[mask], est[mask], edges, min_count)
            binned[sel_name][label] = res
            for b in range(len(edges) - 1):
                rows.append({
                    "epoch": float(epoch), "target": target, "range": range_label,
                    "selection": sel_name, "estimator": label,
                    "bin_lo": edges[b], "bin_hi": edges[b + 1],
                    "n": int(res["n"][b]), "median_pct_err": res["median_pct_err"][b],
                    "q25_pct_err": res["q25_pct_err"][b], "q75_pct_err": res["q75_pct_err"][b],
                })

    draw_energy_dependence(binned, edges, out_file, target=target, epoch=epoch,
                           n_in_range=n_in_range, min_count=min_count, y_clip=y_clip,
                           labels=labels)
    return rows


def draw_energy_dependence(binned: Dict[str, Dict[str, Dict[str, np.ndarray]]],
                           edges: Sequence[float], out_file: str, *, target: str, epoch: float,
                           n_in_range: Dict[str, int], min_count: int = MIN_EVENTS_PER_BIN,
                           sample_label: str = "Validation set",
                           y_clip: Optional[float] = None,
                           labels: Optional[Dict[str, str]] = None) -> None:
    """
    Draw the figure from already-binned numbers (the plotting half of plot_energy_dependence).

    binned      : selection -> estimator -> {"median_pct_err", "q25_pct_err", "q75_pct_err"},
                  arrays of len(edges) - 1 (NaN = bin not drawn); one panel per selection, the
                  estimators in the given order (the model first)
    n_in_range  : selection -> number of events inside [edges[0], edges[-1]] (panel title)
    y_clip      : None (default): the y-axis fits every bar. A number (percent): the IQR bars
                  are only followed out to +-y_clip, the medians always (so the axis goes beyond
                  +-y_clip only to show a median); a bar that is cut ends in a triangle at the
                  axis edge. Without this, one bin with a -100 % tail (estimator = 0 for a
                  quarter of its events) squashes everything else.
    labels      : estimator key -> legend text (default: the key), e.g. for a calibrated
                  estimator "shwCalE / 1.095 (calibrated)"
    """
    edges = np.asarray(edges, dtype=float)
    n_cols = len(binned)
    fig, axes = plt.subplots(1, n_cols, figsize=(6.5 * n_cols, 4.8), sharey=True, squeeze=False)

    y_lim = None
    if y_clip is not None:
        def _finite(key):
            v = [np.asarray(r[key], dtype=float) for per_est in binned.values() for r in per_est.values()]
            v = np.concatenate(v) if v else np.array([])
            return v[np.isfinite(v)]
        med, bar_lo, bar_hi = _finite("median_pct_err"), _finite("q25_pct_err"), _finite("q75_pct_err")
        # bars are clipped at +-y_clip, the medians never: the axis always shows every median
        lo = min([0.0] + ([max(float(bar_lo.min()), -y_clip)] if bar_lo.size else [])
                 + ([float(med.min())] if med.size else []))
        hi = max([0.0] + ([min(float(bar_hi.max()), y_clip)] if bar_hi.size else [])
                 + ([float(med.max())] if med.size else []))
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        y_lim = (lo - pad, hi + pad)

    for c, (sel_name, per_est) in enumerate(binned.items()):
        ax = axes[0, c]
        ax.axhline(0.0, color="#666666", lw=1.0, ls="--")   # kGray+2

        n_est = len(per_est)
        centres = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        for k, (label, res) in enumerate(per_est.items()):
            colour = estimator_colour(label, k)
            med = np.asarray(res["median_pct_err"], dtype=float)
            q_lo = np.asarray(res["q25_pct_err"], dtype=float)
            q_hi = np.asarray(res["q75_pct_err"], dtype=float)
            ax.stairs(med, edges, color=colour, ls=_LINESTYLES[k % len(_LINESTYLES)], lw=2.0,
                      label=f"{(labels or {}).get(label, label)} (median, bars: IQR)", baseline=None)
            # IQR bars, asymmetric about the median; spread the estimators across the middle
            # half of each bin so their bars do not sit on top of each other
            x = centres + widths * 0.5 * ((k + 0.5) / n_est - 0.5)
            ok = np.isfinite(med)
            yerr = np.vstack([med[ok] - q_lo[ok], q_hi[ok] - med[ok]])
            ax.errorbar(x[ok], med[ok], yerr=yerr, fmt="o", ms=2.5, color=colour,
                        elinewidth=1.0, capsize=1.5, lw=0)
            if y_lim is not None:
                for ends, edge, marker in ((q_lo, y_lim[0], "v"), (q_hi, y_lim[1], "^")):
                    cut = ok & np.isfinite(ends) & ((ends < y_lim[0]) if marker == "v" else (ends > y_lim[1]))
                    if np.any(cut):
                        ax.plot(x[cut], np.full(int(cut.sum()), edge), ls="none", marker=marker,
                                ms=5, color=colour, clip_on=False)

        if y_lim is not None:
            ax.set_ylim(*y_lim)
        ax.set_title(f"{sel_name}  (N = {int(n_in_range.get(sel_name, 0))} in range)",
                     fontsize="medium")
        ax.set_xlabel(f"true {target} [GeV]")
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        if c == 0:
            ax.set_ylabel("percent error 100 x (est - true) / true [%]\nmedian, bars: 25th-75th pct")
            ax.legend(fontsize="small")

    width = edges[1] - edges[0]
    clip_note = "" if y_lim is None else "; bars ending in a triangle leave the axis"
    fig.suptitle(
        f"{sample_label}, {target}: {edges[0]:g}-{edges[-1]:g} GeV, {width:g} GeV bins - "
        f"after epoch {epoch:.0f}\n(bars: interquartile range, 25th-75th percentile; bins with fewer than {min_count} events are not drawn{clip_note})",
        fontsize="medium",
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    fig.savefig(out_file, dpi=150, transparent=True)
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Low-energy figure of merit (used for monitoring and, optionally, for model selection)
# ------------------------------------------------------------------------------------------

LOW_E_SCORE_RANGE = (0.3, 1.5)   # GeV, the part of the nu-e recoil spectrum the analysis uses
LOW_E_SCORE_BIN_GEV = 0.1


def low_energy_score(true: np.ndarray, pred: np.ndarray, mask: np.ndarray = None,
                     lo: float = LOW_E_SCORE_RANGE[0], hi: float = LOW_E_SCORE_RANGE[1],
                     width: float = LOW_E_SCORE_BIN_GEV, min_count: int = MIN_EVENTS_PER_BIN,
                     bias_weight: float = 1.0) -> Dict[str, float]:
    """
    Resolution and bias of one estimator in [lo, hi) GeV of true energy, in bins of `width`.

    Per bin, from the percent error 100 * (pred - true) / true of the events with
    mask & (true > 0) & finite pred:
        res = IQR / 2 = (q75 - q25) / 2      (spread, robust)
        bias = median
    Returned (all in percent, NaN when no bin has min_count events):
        res_iqr  : mean over bins of res
        abs_bias : mean over bins of |bias|
        score    : res_iqr + bias_weight * abs_bias   (lower is better)
        n_bins   : number of bins that entered the means
    Bins are weighted equally (not by their number of events), so the lowest-energy bins count
    as much as the populated ones.
    """
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    sel = np.isfinite(true) & np.isfinite(pred) & (true > 0)
    if mask is not None:
        sel &= np.asarray(mask, dtype=bool)
    n_bins = int(round((hi - lo) / width))
    edges = np.linspace(lo, lo + n_bins * width, n_bins + 1)
    res = binned_median_pct_error(true[sel], pred[sel], edges, min_count)
    ok = np.isfinite(res["median_pct_err"])
    if not np.any(ok):
        nan = float("nan")
        return {"res_iqr": nan, "abs_bias": nan, "score": nan, "n_bins": 0}
    r = 0.5 * (res["q75_pct_err"][ok] - res["q25_pct_err"][ok])
    b = np.abs(res["median_pct_err"][ok])
    return {
        "res_iqr": float(np.mean(r)),
        "abs_bias": float(np.mean(b)),
        "score": float(np.mean(r) + bias_weight * np.mean(b)),
        "n_bins": int(ok.sum()),
    }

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

Two binnings are drawn per target:
    full : the whole true-energy range of the validation set, 0 to max (coarse bins)
    lowE : 0 to 1.5 GeV with finer bins, where the magnetic-moment signal lives

Only events with E_true > 0 and a finite value for every estimator are used, so all estimators
are compared on exactly the same events. The statistics are unweighted (natural spectrum).
"""

import os
from typing import Dict, List, Sequence

import numpy as np
import matplotlib.pyplot as plt

# Standard estimators to compare against, per target. Only columns that are present in the
# config "eval_columns" are used. Override with the config key "reco_comparison".
DEFAULT_RECO_ESTIMATORS: Dict[str, List[str]] = {
    "trueLepE": ["nueRecoLepE", "shwCalE"],  # kEME_2024, and the analysis' leading-shower energy
    "trueE": ["nueRecoE"],                    # kNueEnergy2024
}

# Fixed colour (and line style) per estimator slot, in order: transformer first, then the
# standard estimators. The line style is a second encoding so the curves stay distinguishable
# without colour.
_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
_LINESTYLES = ["-", "--", "-.", ":"]

MIN_EVENTS_PER_BIN = 20

IQR_LO_PCT = 25.0       # lower end of the error bar (percentile of the percent error)
IQR_HI_PCT = 75.0       # upper end of the error bar

N_BINS_FULL = 25        # bins over the full range [0, max true energy]
LOW_E_MAX_GEV = 1.5     # upper edge of the low-energy plot
LOW_E_BIN_GEV = 0.05    # bin width of the low-energy plot (30 bins)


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


def plot_energy_dependence(true: np.ndarray, estimators: Dict[str, np.ndarray],
                           selections: Dict[str, np.ndarray], edges: Sequence[float],
                           out_file: str, *, target: str, epoch: float, range_label: str,
                           min_count: int = MIN_EVENTS_PER_BIN) -> List[Dict]:
    """
    Draw one figure for one target and one binning: a panel per event selection, each a 1D
    histogram of the median percent error vs true energy, one step line per estimator, with
    asymmetric error bars spanning the interquartile range (25th-75th percentile) in each bin.

    true        : true values of the target, shape (n,)
    estimators  : label -> estimated values, shape (n,); the first entry is the model
    selections  : label -> boolean mask, shape (n,), e.g. {"all validation": ..., "passAnaFull": ...}
    out_file    : path the figure is written to (overwritten every epoch)
    range_label : name of the binning, e.g. "full" or "lowE" (goes into the CSV rows)

    Returns the binned numbers as a list of rows (for a CSV).
    """
    edges = np.asarray(edges, dtype=float)
    good = np.isfinite(true) & (true > 0)
    for v in estimators.values():
        good &= np.isfinite(v)

    n_cols = len(selections)
    fig, axes = plt.subplots(1, n_cols, figsize=(6.5 * n_cols, 4.8), sharey=True, squeeze=False)
    rows: List[Dict] = []

    for c, (sel_name, sel_mask) in enumerate(selections.items()):
        ax = axes[0, c]
        mask = good & sel_mask
        in_range = mask & (true >= edges[0]) & (true <= edges[-1])
        ax.axhline(0.0, color="#555555", lw=1.0, ls="--")

        n_est = len(estimators)
        centres = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        for k, (label, est) in enumerate(estimators.items()):
            res = binned_median_pct_error(true[mask], est[mask], edges, min_count)
            colour = _COLOURS[k % len(_COLOURS)]
            med = res["median_pct_err"]
            ax.stairs(med, edges, color=colour, ls=_LINESTYLES[k % len(_LINESTYLES)], lw=2.0,
                      label=f"{label} (median, bars: IQR)", baseline=None)
            # IQR bars, asymmetric about the median; spread the estimators across the middle
            # half of each bin so their bars do not sit on top of each other
            x = centres + widths * 0.5 * ((k + 0.5) / n_est - 0.5)
            ok = np.isfinite(med)
            yerr = np.vstack([med[ok] - res["q25_pct_err"][ok], res["q75_pct_err"][ok] - med[ok]])
            ax.errorbar(x[ok], med[ok], yerr=yerr, fmt="o", ms=2.5, color=colour,
                        elinewidth=1.0, capsize=1.5, lw=0)
            for b in range(len(edges) - 1):
                rows.append({
                    "epoch": float(epoch), "target": target, "range": range_label,
                    "selection": sel_name, "estimator": label,
                    "bin_lo": edges[b], "bin_hi": edges[b + 1],
                    "n": int(res["n"][b]), "median_pct_err": res["median_pct_err"][b],
                    "q25_pct_err": res["q25_pct_err"][b], "q75_pct_err": res["q75_pct_err"][b],
                })

        ax.set_title(f"{sel_name}  (N = {int(in_range.sum())} in range)", fontsize="medium")
        ax.set_xlabel(f"true {target} [GeV]")
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        if c == 0:
            ax.set_ylabel("percent error 100 x (est - true) / true [%]\nmedian, bars: 25th-75th pct")
            ax.legend(fontsize="small")

    width = edges[1] - edges[0]
    fig.suptitle(
        f"Validation set, {target}: {edges[0]:g}-{edges[-1]:g} GeV, {width:g} GeV bins - "
        f"after epoch {epoch:.0f}\n(bars: interquartile range, 25th-75th percentile; bins with fewer than {min_count} events are not drawn)",
        fontsize="medium",
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return rows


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

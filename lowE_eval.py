"""
Test-set evaluation of the low-energy study (top-level docs/transformer_n0.md §4.4). Reads what MVtrainer.eval() writes into a model directory:

    result.npz                  trueval, prediction (GeV; log targets already converted)
    test_eval_columns.parquet   the config "eval_columns" of the test set, row-aligned
    input.json, training_history.csv, checkpoint_metadata.json, reco_reference.json

Sub-commands
------------
  summary MODEL_DIR [MODEL_DIR ...] [--out DIR]
      Per model: per-bin bias (median) and spread (IQR/2, q16-q84 half-width) of the
      trueLepE percent error for the transformer and the standard reco estimators, for the
      selections all / passAnaFull / passAnaFull & nu-e signal / passAnaFull & background;
      the low-E score (0.3-1.5 GeV); the true-vs-reco migration matrix in the analysis
      binning; the test-set composition per 0.1 GeV. Writes MODEL_DIR/lowE_eval/*.csv,*.png
      and one scoreboard (scoreboard.csv, scoreboard.md) over all given models in --out.
      If the eval columns fluxWgt and xsecWgt exist (re-extracted CSVs), all numbers are also
      computed with the analysis CV weight fluxWgt*xsecWgt ("_cvw" columns).

  calib MODEL_DIR --nominal CSV --shifted CSV [--label calibup] [--max-rows N]
      Calibration robustness: runs the model (Predictor, needs torch) on a nominal and a
      calibration-shifted CSV from the extractors, and compares the per-true-energy-bin median
      of reco/true between the two for the transformer and shwCalE. A robust estimator moves
      by about the size of the calibration shift, not more.

Needs numpy, polars, matplotlib (summary) and torch (calib only).
"""

import argparse
import json
import os
import sys

import numpy as np

TARGET = "trueLepE"
RECO = ["shwCalE", "nueRecoLepE"]
# Drawn calibrated, as est / k (see calibration_factor): the analysis calibrates shwCalE's ~+10 %
# offset away. Tables and the scoreboard have both <col> and <col>_calib; the figure only the
# calibrated one.
CALIBRATE = ["shwCalE"]
CALIB_RANGE = (0.3, 1.5)
CALIB_WIDTH = 0.05
FINE_EDGES = np.round(np.arange(0.0, 1.5001, 0.05), 4)
SCORE_RANGE = (0.3, 1.5)
SCORE_WIDTH = 0.1
HIGH_RANGE = (1.5, 5.0)
# analysis-like reco binning (signal region 0.3-0.4, 0.4-0.5, 0.5-1 GeV in the tech note)
MIGRATION_EDGES = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf])
MIN_COUNT = 20


# ------------------------------------------------------------------------------------------
# weighted statistics
# ------------------------------------------------------------------------------------------

def _nova_colour(name, slot):
    """Estimator colour, NOvA line cycle; same rule as transformer_ee/train/energy_plots.estimator_colour."""
    cyc = ["#000000", "#EE0000", "#0000EE", "#009E73", "#CC79A7", "#56B4E9", "#F0E442"]
    n = name.lower()
    if n.startswith(("transformer", "n0", "pred")):
        return cyc[1]
    if n.startswith("shwcale"):
        return cyc[2]
    if n.startswith("nuereco"):
        return cyc[3]
    return cyc[4 + slot % 3]

def wpercentile(x, q, w=None):
    """Percentiles q (0-100) of x with optional non-negative weights w."""
    x = np.asarray(x, dtype=float)
    if w is None:
        return np.percentile(x, q)
    w = np.asarray(w, dtype=float)
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return np.full(len(np.atleast_1d(q)), np.nan)
    cw = (cw - 0.5 * w) / cw[-1]
    return np.interp(np.asarray(q, dtype=float) / 100.0, cw, x)


def binned_stats(true, est, edges, w=None, min_count=MIN_COUNT):
    """Per bin of true: n, median, q25, q75, q16, q84 of 100*(est-true)/true."""
    idx = np.digitize(true, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        sel = idx == b
        n = int(sel.sum())
        r = {"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": n}
        if n >= min_count:
            pct = 100.0 * (est[sel] - true[sel]) / true[sel]
            q = wpercentile(pct, [16, 25, 50, 75, 84], None if w is None else w[sel])
            r.update({"q16": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q84": q[4],
                      "res_iqr": 0.5 * (q[3] - q[1]), "res68": 0.5 * (q[4] - q[0])})
        else:
            r.update({k: np.nan for k in ("q16", "q25", "median", "q75", "q84", "res_iqr", "res68")})
        rows.append(r)
    return rows


def score(true, est, lo, hi, width, w=None):
    n_bins = int(round((hi - lo) / width))
    edges = np.linspace(lo, lo + n_bins * width, n_bins + 1)
    rows = [r for r in binned_stats(true, est, edges, w) if np.isfinite(r["median"])]
    if not rows:
        return {"res_iqr": np.nan, "abs_bias": np.nan, "score": np.nan, "n_bins": 0}
    res = float(np.mean([r["res_iqr"] for r in rows]))
    bias = float(np.mean([abs(r["median"]) for r in rows]))
    return {"res_iqr": res, "abs_bias": bias, "score": res + bias, "n_bins": len(rows)}


def calibration_factor(true, est, mask):
    """k = median over 0.05 GeV bins in true 0.3-1.5 GeV of the per-bin median of est / true
    (unweighted), on the events in mask. Same definition as the training figures
    (transformer_ee/train/energy_plots.calibration_factor)."""
    n_bins = int(round((CALIB_RANGE[1] - CALIB_RANGE[0]) / CALIB_WIDTH))
    edges = np.linspace(CALIB_RANGE[0], CALIB_RANGE[0] + n_bins * CALIB_WIDTH, n_bins + 1)
    med = np.array([r["median"] for r in binned_stats(true[mask], est[mask], edges)])
    med = med[np.isfinite(med)]
    return float(np.median(1.0 + med / 100.0)) if med.size else float("nan")


# ------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------
def load_model_dir(model_dir):
    import polars as pl

    with open(os.path.join(model_dir, "input.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    res = np.load(os.path.join(model_dir, "result.npz"))
    targets = list(cfg["target"])
    if TARGET not in targets:
        raise SystemExit(f"{model_dir}: target {TARGET} not trained")
    j = targets.index(TARGET)
    true = res["trueval"][:, j].astype(float)
    pred = res["prediction"][:, j].astype(float)
    pq = os.path.join(model_dir, "test_eval_columns.parquet")
    extra = pl.read_parquet(pq) if os.path.exists(pq) else None
    cols = {}
    if extra is not None:
        if extra.height != len(true):
            raise SystemExit(f"{model_dir}: eval columns ({extra.height}) and results ({len(true)}) differ")
        cols = {c: extra[c].to_numpy().astype(float) for c in extra.columns}
    return cfg, true, pred, cols


def selections(cols, n):
    sels = {"all": np.ones(n, dtype=bool)}
    if "passAnaFull" in cols:
        full = cols["passAnaFull"] > 0.5
        sels["passAnaFull"] = full
        if "isNuoneSig" in cols:
            sig = cols["isNuoneSig"] > 0.5
            sels["passAnaFull_nuoneSig"] = full & sig
            sels["passAnaFull_bkg"] = full & ~sig
    return sels


def cv_weight(cols):
    if "fluxWgt" in cols and "xsecWgt" in cols:
        w = cols["fluxWgt"] * cols["xsecWgt"]
        return np.where(np.isfinite(w) & (w > 0), w, 0.0)
    return None


# ------------------------------------------------------------------------------------------
# summary
# ------------------------------------------------------------------------------------------
def summarize(model_dir):
    import polars as pl
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg, true, pred, cols = load_model_dir(model_dir)
    out_dir = os.path.join(model_dir, "lowE_eval")
    os.makedirs(out_dir, exist_ok=True)
    good = np.isfinite(true) & (true > 0) & np.isfinite(pred)
    estimators = {"transformer": pred}
    for c in RECO:
        if c in cols:
            estimators[c] = cols[c]
            good &= np.isfinite(cols[c])
    sels = selections(cols, len(true))
    calib = {}
    for c in CALIBRATE:
        if c in estimators:
            k = calibration_factor(true, cols[c], good & sels.get("passAnaFull", sels["all"]))
            if np.isfinite(k) and k > 0:
                calib[c] = k
                estimators[c + "_calib"] = cols[c] / k
                print(f"{model_dir}: {c} calibration k = {k:.4f} (test set)")
    cvw = cv_weight(cols)
    weightings = {"": None} if cvw is None else {"": None, "_cvw": cvw}

    # per-bin tables
    rows = []
    for wname, w in weightings.items():
        for sname, smask in sels.items():
            m = good & smask
            for ename, est in estimators.items():
                for r in binned_stats(true[m], est[m], FINE_EDGES, None if w is None else w[m]):
                    rows.append({"weighting": wname or "none", "selection": sname, "estimator": ename, **r})
    pl.DataFrame(rows).write_csv(os.path.join(out_dir, "binned_lowE.csv"))

    # figure: median and IQR band per estimator, passAnaFull (or all)
    sname = "passAnaFull" if "passAnaFull" in sels else "all"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    centres = 0.5 * (FINE_EDGES[:-1] + FINE_EDGES[1:])
    drawn = [e for e in estimators if e not in calib]    # calibrated instead of raw
    for k, ename in enumerate(drawn):
        sub = [r for r in rows if r["weighting"] == "none" and r["selection"] == sname and r["estimator"] == ename]
        med = np.array([r["median"] for r in sub])
        res = np.array([r["res_iqr"] for r in sub])
        label = f"{ename[:-6]} / {calib[ename[:-6]]:.3f} (calibrated)" if ename.endswith("_calib") else ename
        axes[0].plot(centres, med, "o-", ms=3, color=_nova_colour(ename, k), label=label)
        axes[0].fill_between(centres, [r["q25"] for r in sub], [r["q75"] for r in sub],
                             color=_nova_colour(ename, k), alpha=0.15, lw=0)
        axes[1].plot(centres, res, "o-", ms=3, color=_nova_colour(ename, k), label=ename)
    axes[0].axhline(0, color="#666666", ls="--", lw=1)
    axes[0].set_ylabel("percent error: median, band = IQR [%]")
    axes[1].set_ylabel("IQR/2 of percent error [%]")
    for ax in axes:
        ax.set_xlabel(f"true {TARGET} [GeV]")
        ax.grid(True, ls=":", lw=0.5)
        ax.axvspan(*SCORE_RANGE, color="#999999", alpha=0.08)
    axes[0].legend(fontsize="small")
    fig.suptitle(f"{cfg.get('variant', os.path.basename(model_dir))}: test set, {sname}", fontsize="medium")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lowE_bias_resolution.png"), dpi=150, transparent=True)
    plt.close(fig)

    # migration matrices (row = true bin, normalised per true bin)
    mig = {}
    m = good & sels.get("passAnaFull", sels["all"])
    for ename, est in estimators.items():
        h = np.histogram2d(true[m], est[m], bins=[MIGRATION_EDGES, MIGRATION_EDGES])[0]
        mig[ename] = h
        norm = h / np.maximum(h.sum(axis=1, keepdims=True), 1)
        labels = [f"{a:g}-{b:g}" for a, b in zip(MIGRATION_EDGES[:-1], MIGRATION_EDGES[1:])]
        pl.DataFrame({"true_bin": labels, **{f"reco_{l}": norm[:, i] for i, l in enumerate(labels)}}).write_csv(
            os.path.join(out_dir, f"migration_{ename}.csv"))

    # composition of the test set per 0.1 GeV of trueLepE (all selected events and passAnaFull)
    comp_rows = []
    cats = [c for c in ("isNuoneSig", "isNueCC", "isNumuCC", "isNC") if c in cols]
    edges01 = np.round(np.arange(0.0, 5.0001, 0.1), 4)
    for sname2 in ("all", "passAnaFull"):
        if sname2 not in sels:
            continue
        mm = sels[sname2] & np.isfinite(true)
        row = {"selection": sname2, "bin": "trueLepE<=0", "n": int((mm & (true <= 0)).sum())}
        for c in cats:
            row[c] = int((mm & (true <= 0) & (cols[c] > 0.5)).sum())
        if "sampleID" in cols:
            for s in (0, 1, 2):
                row[f"sample{s}"] = int((mm & (true <= 0) & (cols["sampleID"] == s)).sum())
        comp_rows.append(row)
        idx = np.digitize(true, edges01) - 1
        for b in range(len(edges01) - 1):
            sel = mm & (idx == b) & (true > 0)
            row = {"selection": sname2, "bin": f"{edges01[b]:.1f}-{edges01[b + 1]:.1f}", "n": int(sel.sum())}
            for c in cats:
                row[c] = int((sel & (cols[c] > 0.5)).sum())
            if "sampleID" in cols:
                for s in (0, 1, 2):
                    row[f"sample{s}"] = int((sel & (cols["sampleID"] == s)).sum())
            comp_rows.append(row)
    pl.DataFrame(comp_rows).write_csv(os.path.join(out_dir, "composition_test.csv"))

    # scoreboard row
    sb = {"variant": cfg.get("variant", ""), "model_dir": os.path.basename(os.path.normpath(model_dir))}
    for c, k in calib.items():
        sb[f"{c}_calib_k"] = k
    hist_path = os.path.join(model_dir, "training_history.csv")
    if os.path.exists(hist_path):
        sb["epochs"] = pl.read_csv(hist_path).height
    meta_path = os.path.join(model_dir, "checkpoint_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        sb["best_epoch"] = meta.get("best_model", {}).get("epoch")
        sb["selected_on"] = meta.get("best_model", {}).get("selection_metric", "valid_loss")
    for wname, w in weightings.items():
        for sname2, smask in sels.items():
            mm = good & smask
            for ename, est in estimators.items():
                sc = score(true[mm], est[mm], *SCORE_RANGE, SCORE_WIDTH, None if w is None else w[mm])
                hi = score(true[mm], est[mm], *HIGH_RANGE, 0.5, None if w is None else w[mm])
                key = f"{ename}_{sname2}{wname}"
                sb[f"{key}_res"] = sc["res_iqr"]
                sb[f"{key}_bias"] = sc["abs_bias"]
                sb[f"{key}_score"] = sc["score"]
                sb[f"{key}_res_1p5to5"] = hi["res_iqr"]
    for ename, h in mig.items():
        below = h[:2].sum()          # true < 0.3 GeV
        sb[f"{ename}_frac_true_lt0p3_reco_ge0p3"] = float(h[:2, 2:].sum() / below) if below else np.nan
        above = h[2:].sum()
        sb[f"{ename}_frac_true_ge0p3_reco_lt0p3"] = float(h[2:, :2].sum() / above) if above else np.nan
    with open(os.path.join(out_dir, "scoreboard_row.json"), "w", encoding="utf-8") as f:
        json.dump(sb, f, indent=2, default=float)
    print(f"{model_dir}: wrote {out_dir}")
    return sb


def write_scoreboard(rows, out):
    import polars as pl

    os.makedirs(out, exist_ok=True)
    df = pl.DataFrame(rows)
    df.write_csv(os.path.join(out, "scoreboard.csv"))
    sel = "passAnaFull" if any("passAnaFull_score" in k for k in df.columns) else "all"
    show = ["variant", "best_epoch", "selected_on"]
    for e in ["transformer"] + RECO + [c + "_calib" for c in CALIBRATE]:
        for s in (f"{sel}_res", f"{sel}_bias", f"{sel}_nuoneSig_res" if sel != "all" else None,
                  f"{sel}_res_1p5to5"):
            if s and f"{e}_{s}" in df.columns:
                show.append(f"{e}_{s}")
    for c in ("transformer_frac_true_lt0p3_reco_ge0p3", "shwCalE_frac_true_lt0p3_reco_ge0p3"):
        if c in df.columns:
            show.append(c)
    show = [c for c in show if c in df.columns]
    lines = ["| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    for r in df.select(show).iter_rows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    with open(os.path.join(out, "scoreboard.md"), "w", encoding="utf-8") as f:
        f.write(f"Low-E scoreboard (test set, true {TARGET} {SCORE_RANGE[0]}-{SCORE_RANGE[1]} GeV, "
                f"{SCORE_WIDTH} GeV bins; res = mean IQR/2 [%], bias = mean |median| [%])\n\n")
        f.write("\n".join(lines) + "\n")
    print("scoreboard:", os.path.join(out, "scoreboard.md"))


# ------------------------------------------------------------------------------------------
# calibration robustness
# ------------------------------------------------------------------------------------------
def calib(model_dir, nominal, shifted, label, max_rows):
    import pandas as pd
    import polars as pl
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from transformer_ee.inference.pred import Predictor

    out_dir = os.path.join(model_dir, "lowE_eval")
    os.makedirs(out_dir, exist_ok=True)
    edges = np.round(np.arange(0.1, 1.5001, 0.1), 4)
    with open(os.path.join(model_dir, "input.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    j = list(cfg["target"]).index(TARGET)
    per_sample = {}
    for name, path in (("nominal", nominal), (label, shifted)):
        df = pd.read_csv(path, nrows=max_rows)
        pred = Predictor(model_dir, df).go()[:, j]
        true = df[TARGET].to_numpy(dtype=float)
        sel = np.isfinite(true) & (true > 0)
        if "passAnaFull" in df.columns:
            sel &= df["passAnaFull"].to_numpy() > 0.5
        per_sample[name] = {
            "transformer": binned_stats(true[sel], pred[sel], edges),
            "shwCalE": binned_stats(true[sel], df["shwCalE"].to_numpy(dtype=float)[sel], edges),
        }
    rows = []
    for est in ("transformer", "shwCalE"):
        for a, b in zip(per_sample["nominal"][est], per_sample[label][est]):
            rows.append({"estimator": est, "bin_lo": a["bin_lo"], "bin_hi": a["bin_hi"],
                         "median_nominal": a["median"], f"median_{label}": b["median"],
                         "shift_pct": b["median"] - a["median"], "n_nominal": a["n"], f"n_{label}": b["n"]})
    path = os.path.join(out_dir, f"calib_{label}.csv")
    pl.DataFrame(rows).write_csv(path)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("model_dirs", nargs="+")
    s.add_argument("--out", default="lowE_scoreboard")
    c = sub.add_parser("calib")
    c.add_argument("model_dir")
    c.add_argument("--nominal", required=True)
    c.add_argument("--shifted", required=True)
    c.add_argument("--label", default="calibup")
    c.add_argument("--max-rows", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "summary":
        write_scoreboard([summarize(d) for d in a.model_dirs], a.out)
    else:
        calib(a.model_dir, a.nominal, a.shifted, a.label, a.max_rows)


if __name__ == "__main__":
    main()

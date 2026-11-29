"""
Redraw energy-dependence figures of an already trained model from its energy_dependence.csv,
in exactly the style MVtrainer draws them during training (same drawing function,
transformer_ee/train/energy_plots.draw_energy_dependence).

Needs only numpy, pandas and matplotlib: no torch, no model, no data. The binned numbers
(n, median, 25th and 75th percentile of the percent error per true-energy bin, per selection,
estimator and epoch) are already in the CSV.

Typical use: models trained before the 0.2-1.5 GeV "focus" figure existed. Their CSV has the
"lowE" rows (0-1.5 GeV in 0.05 GeV bins); the bins from 0.2 GeV up are exactly the focus bins,
so the figure is the same as the one training now writes as energy_dependence_<target>_focus.png.

    python plotting/energy_dependence_from_csv.py MODEL_DIR [MODEL_DIR ...]
        [--epoch last|best|N] [--lo 0.2] [--hi 1.5] [--source lowE] [--suffix _focus]
        [--targets trueLepE trueE] [--out-dir DIR] [--y-clip 40]

--epoch  last (default): the last epoch in the CSV, like the figures training leaves behind;
         best: the epoch of best_model.zip (checkpoint_metadata.json); N: 1-based epoch number,
         as in the figure titles ("after epoch N") and the CSV "epoch" column.
--y-clip y-axis at most +-40 % by default, as training draws the focus figure; bars that are
         cut end in a triangle. 0 = fit every bar (as the full and lowE figures).
--source which binning of the CSV to take the bins from (lowE, full, focus).
Output: <out-dir or MODEL_DIR>/energy_dependence_<target><suffix>.png, plus "_epochNN" in the
name when --epoch is not "last". Existing files of the same name are overwritten.
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

_EP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                        "transformer_ee", "train", "energy_plots.py")


def _load_energy_plots():
    """Import energy_plots.py by path: importing the transformer_ee package would pull in torch."""
    spec = importlib.util.spec_from_file_location("energy_plots", os.path.normpath(_EP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ep = _load_energy_plots()


def pick_epoch(df: pd.DataFrame, model_dir: str, which: str) -> float:
    epochs = sorted(df["epoch"].unique())
    if which == "last":
        return epochs[-1]
    if which == "best":
        with open(os.path.join(model_dir, "checkpoint_metadata.json")) as f:
            meta = json.load(f)
        e = float(meta["best_model"]["epoch"]) + 1.0   # metadata is 0-based, CSV 1-based
    else:
        e = float(which)
    if e not in epochs:
        sys.exit(f"{model_dir}: epoch {e:g} not in energy_dependence.csv (has {epochs[0]:g}-{epochs[-1]:g})")
    return e


def redraw(model_dir: str, *, epoch: str, lo: float, hi: float, source: str, suffix: str,
           targets, out_dir: str, y_clip=None) -> list:
    df = pd.read_csv(os.path.join(model_dir, "energy_dependence.csv"))
    e = pick_epoch(df, model_dir, epoch)
    tol = 1e-6
    written = []
    for target in (targets or list(dict.fromkeys(df["target"]))):
        d = df[(df["epoch"] == e) & (df["target"] == target) & (df["range"] == source)
               & (df["bin_lo"] >= lo - tol) & (df["bin_hi"] <= hi + tol)]
        if d.empty:
            print(f"[skip] {model_dir}: no {source} rows for {target} in {lo:g}-{hi:g} GeV")
            continue
        binned, n_in_range, edges = {}, {}, None
        # keep the selection and estimator order of the CSV (= the order training drew them)
        for sel in dict.fromkeys(d["selection"]):
            ds = d[d["selection"] == sel]
            binned[sel] = {}
            for est in dict.fromkeys(ds["estimator"]):
                de = ds[ds["estimator"] == est].sort_values("bin_lo")
                ed = np.append(de["bin_lo"].to_numpy(), de["bin_hi"].to_numpy()[-1])
                if edges is None:
                    edges = ed
                elif len(ed) != len(edges) or not np.allclose(ed, edges):
                    sys.exit(f"{model_dir}: inconsistent bins for {target}/{sel}/{est}")
                binned[sel][est] = {k: de[k].to_numpy(dtype=float)
                                    for k in ("median_pct_err", "q25_pct_err", "q75_pct_err")}
                # every estimator is evaluated on the same events, so any one gives the count
                n_in_range[sel] = int(de["n"].sum())
        if abs(edges[0] - lo) > tol or abs(edges[-1] - hi) > tol:
            print(f"[note] {model_dir}: {source} bins cover {edges[0]:g}-{edges[-1]:g} GeV, "
                  f"not exactly {lo:g}-{hi:g} GeV")
        safe = target.replace("/", "_").replace(" ", "_")
        tag = "" if epoch == "last" else f"_epoch{int(e):02d}"
        out = os.path.join(out_dir or model_dir, f"energy_dependence_{safe}{suffix}{tag}.png")
        ep.draw_energy_dependence(binned, edges, out, target=target, epoch=e,
                                  n_in_range=n_in_range, y_clip=y_clip)
        written.append(out)
        print(f"wrote {out}  (epoch {e:g}, {len(edges) - 1} bins)")
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dirs", nargs="+")
    p.add_argument("--epoch", default="last", help="last | best | 1-based epoch number")
    p.add_argument("--lo", type=float, default=ep.FOCUS_E_MIN_GEV)
    p.add_argument("--hi", type=float, default=ep.FOCUS_E_MAX_GEV)
    p.add_argument("--source", default="lowE", choices=["lowE", "full", "focus"])
    p.add_argument("--suffix", default="_focus")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--y-clip", type=float, default=ep.FOCUS_Y_CLIP_PCT,
                   help="y-axis limit in %% (bars beyond end in a triangle); 0 = fit every bar")
    a = p.parse_args(argv)
    for m in a.model_dirs:
        redraw(m, epoch=a.epoch, lo=a.lo, hi=a.hi, source=a.source, suffix=a.suffix,
               targets=a.targets, out_dir=a.out_dir, y_clip=a.y_clip or None)


if __name__ == "__main__":
    main()

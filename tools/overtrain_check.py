#!/usr/bin/env python3
"""Overtraining check (binned-fit plan section B.4, gate G2).

The nominal MC used for the fit templates contains N0's training events. If N0 is more accurate
on its training events than on unseen ones, MC templates would look better resolved than data.
This compares bias and resolution on the TRAIN and TEST splits, per 0.1 GeV bin of true
trueLepE in 0.3-1.5 GeV, for passAnaFull events, with raw shwCalE as a control that must show
no train/test difference.

The split is rebuilt exactly as training did (get_numpy_dataloaders: same seed, same
statistics). As a check of that, the recomputed test predictions are compared with result.npz.

Usage (from the transformer_ee repo root, in the training env, GPU if available):
    python tools/overtrain_check.py MODEL_DIR --out OUTDIR [--array-cache DIR] [--num-workers 4]
Writes OUTDIR/overtrain_check.json, overtrain_check.md and train_eval.parquet.
Exit code 0 = ran (decision in the json), 2 = could not run.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EDGES = np.round(np.arange(0.3, 1.5001, 0.1), 4)
TOL = 0.2  # per cent, absolute (plan B.4)


def stats_in_bins(true, ratio, edges=EDGES, nboot=50, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        r = ratio[(true > lo) & (true <= hi)]
        if len(r) < 50:
            rows.append(dict(lo=lo, hi=hi, n=int(len(r)), bias=np.nan, res=np.nan, bias_err=np.nan, res_err=np.nan))
            continue
        q = np.percentile(r, [25, 50, 75])
        bs = []
        for _ in range(nboot):
            s = r[rng.integers(0, len(r), len(r))]
            qs = np.percentile(s, [25, 50, 75])
            bs.append((qs[1] - 1, (qs[2] - qs[0]) / 2))
        bs = np.array(bs)
        rows.append(dict(lo=float(lo), hi=float(hi), n=int(len(r)), bias=100 * (q[1] - 1), res=100 * (q[2] - q[0]) / 2,
                         bias_err=100 * float(bs[:, 0].std()), res_err=100 * float(bs[:, 1].std())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--array-cache", default=os.environ.get("ARRAY_CACHE"))
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=3000)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import polars as pl
    import torch
    from torch.utils.data import DataLoader, Subset
    from transformer_ee.dataloader.np_dataset import get_numpy_dataloaders
    from transformer_ee.inference.load_model_checkpoint import load_model_checkpoint
    from transformer_ee.utils.target_transform import to_physical

    md = os.path.abspath(a.model_dir)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(md, "input.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    os.chdir(ROOT)
    if cfg.get("dataframe_type") != "numpy":
        raise SystemExit("only the numpy data path is supported (N0 uses it)")
    cfg["num_workers"] = a.num_workers
    if a.array_cache:
        cfg["array_cache"] = a.array_cache
    j = list(cfg["target"]).index("trueLepE")
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("device:", dev, flush=True)

    t0 = time.time()
    trl, _, tel, stat = get_numpy_dataloaders(cfg)
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(md, "trainset_stat.json"), encoding="utf-8") as f:
        ref_stat = json.load(f)
    stat_dev = max(abs(stat[k][i] - ref_stat[k][i]) / max(abs(ref_stat[k][i]), 1e-9)
                   for k in ref_stat for i in range(2) if k in stat)
    print("max relative deviation of train statistics from trainset_stat.json:", stat_dev, flush=True)

    net = load_model_checkpoint(md).to(dev).eval()
    extra_names = None

    def run(dataset, sel_rows):
        loader = DataLoader(Subset(dataset, sel_rows), batch_size=a.batch_size, shuffle=False,
                            num_workers=a.num_workers)
        out = []
        with torch.inference_mode():
            for b in loader:
                vec, sca, msk = [x.to(dev) for x in b[:3]]
                out.append(to_physical(net(vec, sca, msk), cfg).float().cpu().numpy()[:, j])
        return np.concatenate(out) if out else np.zeros(0)

    res = np.load(os.path.join(md, "result.npz"))
    report = {"model_dir": md, "device": str(dev), "train_stat_max_rel_dev": float(stat_dev)}
    out = {}
    for name, ds in (("test", tel.dataset), ("train", trl.dataset)):
        ex = ds.extra
        extra_names = ex.columns
        true = ds.arrays["targets"][ds.rows, j].astype(np.float64)
        sel = np.where(ex["passAnaFull"].to_numpy() > 0.5)[0]
        t0 = time.time()
        pred = run(ds, sel)
        print(f"{name}: {len(sel)} passAnaFull events predicted in {time.time() - t0:.0f} s", flush=True)
        if name == "test":
            ref = res["prediction"][sel, j]
            rel = np.abs(pred - ref) / np.maximum(np.abs(ref), 1e-6)
            report["test_closure_vs_result_npz"] = {"n": int(len(rel)), "max_rel": float(rel.max()),
                                                    "frac_rel_lt_1e-4": float(np.mean(rel < 1e-4))}
        shw = ex["shwCalE"].to_numpy()[sel].astype(np.float64)
        t = true[sel]
        out[name] = {"N0": stats_in_bins(t, pred / t), "shwCalE": stats_in_bins(t, shw / t)}
        if name == "train":
            cols = [c for c in ("run", "subrun", "evt", "subevt", "shwCalE", "mode") if c in extra_names]
            df = ex[sel].select(cols).with_columns(pl.Series("trueLepE", t), pl.Series("pred_N0", pred))
            df.write_parquet(os.path.join(a.out, "train_eval.parquet"))

    rows, worst = [], {"N0": [0.0, 0.0], "shwCalE": [0.0, 0.0]}
    for est in ("N0", "shwCalE"):
        for btr, bte in zip(out["train"][est], out["test"][est]):
            db, dr = btr["bias"] - bte["bias"], btr["res"] - bte["res"]
            err_b = float(np.hypot(btr["bias_err"], bte["bias_err"]))
            err_r = float(np.hypot(btr["res_err"], bte["res_err"]))
            rows.append(dict(estimator=est, lo=btr["lo"], hi=btr["hi"], n_train=btr["n"], n_test=bte["n"],
                             bias_train=btr["bias"], bias_test=bte["bias"], d_bias=db, d_bias_err=err_b,
                             res_train=btr["res"], res_test=bte["res"], d_res=dr, d_res_err=err_r))
            if np.isfinite(db):
                worst[est][0] = max(worst[est][0], abs(db))
            if np.isfinite(dr):
                worst[est][1] = max(worst[est][1], abs(dr))
    report["bins"] = rows
    report["max_abs_d_bias_pct"] = {k: v[0] for k, v in worst.items()}
    report["max_abs_d_res_pct"] = {k: v[1] for k, v in worst.items()}
    control_ok = worst["shwCalE"][0] < TOL and worst["shwCalE"][1] < TOL
    n0_ok = worst["N0"][0] < TOL and worst["N0"][1] < TOL
    if not control_ok:
        decision = "inconclusive: the shwCalE control differs between splits (split not reproduced, or statistics)"
    elif n0_ok:
        decision = "use_all_events"
    else:
        decision = "test_split_only"
    report["tolerance_pct_abs"] = TOL
    report["decision"] = decision
    with open(os.path.join(a.out, "overtrain_check.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    lines = ["# Overtraining check (plan B.4)", "",
             f"Decision: **{decision}** (tolerance {TOL} % absolute per bin).", "",
             f"Test closure vs result.npz: {report['test_closure_vs_result_npz']}", "",
             f"Train statistics vs trainset_stat.json, max relative deviation: {stat_dev:.2e}", "",
             "| est | true bin | n train | n test | bias train | bias test | Δbias | res train | res test | Δres |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['estimator']} | {r['lo']:.1f}–{r['hi']:.1f} | {r['n_train']} | {r['n_test']} | "
                     f"{r['bias_train']:.2f} | {r['bias_test']:.2f} | {r['d_bias']:+.2f} ± {r['d_bias_err']:.2f} | "
                     f"{r['res_train']:.2f} | {r['res_test']:.2f} | {r['d_res']:+.2f} ± {r['d_res_err']:.2f} |")
    with open(os.path.join(a.out, "overtrain_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("OVERTRAIN CHECK DECISION:", decision)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # pylint: disable=broad-except
        import traceback
        traceback.print_exc()
        print("OVERTRAIN CHECK: could not run:", exc)
        sys.exit(2)

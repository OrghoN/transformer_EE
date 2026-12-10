#!/usr/bin/env python3
"""
Calibration-shift tests of trained transformer_ee models, and the counting-vs-shape-fit
sensitivity of the nu magnetic-moment analysis.

Method, results and how to run: docs/transformer_n0.md §5 (top-level docs/ of the work area).

Sub-commands (each writes files into --out; run them in this order)
------------------------------------------------------------------------
  testkeys MODEL_DIR [MODEL_DIR ...] --out DIR
      Event keys of the models' TEST split (test_eval_columns.parquet + result.npz). The first
      model defines the key set (use the full-range model, N0); every model gets its own
      column test_row_<variant> (its row in its own result.npz, -1 if absent). No torch.

  build --sample NAME --nominal GLOB --calibup GLOB --calibdown GLOB --out DIR
        [--testkeys DIR/testkeys.parquet] [--subruns FILE] [--csv] [--max-files N]
      Matches nominal and calibration-shifted rows of one sample (nuone / nuecc / ndbg):
        * all variants are restricted to the run/subruns present in all three (handles the
          batch-2-only nd_bg shifted sets and failed grid jobs);
        * with --testkeys, nominal rows are restricted to the models' test split (key
          run/subrun/evt/subevt + shwCalE + trueLepE within tolerance, 1:1 only);
        * nominal <-> shifted twins are matched on (run, subrun, evt, trueE, trueLepE) as
          written in the CSV; ambiguous keys are dropped.
      Writes table_<sample>.parquet (scalar columns, one row per (variant, slice)),
      build_report_<sample>.json and, with --csv, eval_<sample>_<variant>.csv (full rows of the
      kept slices + match_id + test_row_* columns) for `infer`. No torch.

  infer MODEL_DIR CSV --out DIR [--scale F --scale-set calo|calo_bpf] [--device cuda]
      Runs the model (Predictor) on an eval CSV, optionally with the calorimetric inputs scaled
      by F (synthetic calibration shift). Writes pred/<variant>/<csvstem>[__<set>_<F>].parquet.
      Needs torch.

  closure MODEL_DIR PRED_PARQUET --out DIR
      Inference-path closure: predictions of `infer` on nominal test-split events vs the
      training job's own result.npz. Exit code 1 if < 99.9 % agree to 1e-4. No torch.

  response --table DIR/table_<sample>.parquet [--pred-dir DIR/pred/<variant> ...] --out DIR
      (a) event-matched response rho = E(shift)/E(nominal) per true-energy bin, real and
      synthetic shifts; (b) per-variant bias/resolution; (c) selection migration. No torch.

  cutflow --table DIR/table_<sample>.parquet --out DIR
      Which analysis cut makes passAnaFull flip under the calibration shift. No torch.

  sensitivity --tables T1 T2 T3 [--pred-dir DIR ...] --out DIR
      Asimov mu_90 for the tech-note counting experiment (closure 1.29e-9 muB) and for binned
      fits in the reco electron energy of each estimator, with measured calibration templates;
      resolution scan. Writes sensitivity.json, sensitivity.md, sensitivity_scan.csv. No torch.

Needs numpy, polars (and pandas + torch for `infer`, matplotlib for the response figure).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from lowE_eval import binned_stats, calibration_factor, wpercentile  # noqa: E402

TARGET = "trueLepE"
VARIANTS = ("nominal", "calibup", "calibdown")
SHIFTS = ("calibup", "calibdown")
KEY = ["run", "subrun", "evt", "subevt"]
TRUTH_KEY = ["run", "subrun", "evt", "trueE", "trueLepE"]
INT_COLS = ("run", "subrun", "evt", "subevt", "sampleID")
REL_TOL = 1e-5
ABS_TOL = 1e-6

# inputs scaled by a synthetic calibration shift (`infer --scale`): the training noise list + vtxE
CALO_VECTOR = ["png.calE", "png.bpf[0].overlapE", "png.bpf[1].overlapE", "png.bpf[2].overlapE"]
CALO_SCALAR = ["calE", "orphCalE", "remPngCalE", "shwCalE", "vtxE"]
BPF_VECTOR = [f"png.bpf[{k}].{q}" for k in range(3)
              for q in ("energy", "momentum.x", "momentum.y", "momentum.z")]
SCALE_SETS = {
    "calo": (CALO_VECTOR, CALO_SCALAR),
    "calo_bpf": (CALO_VECTOR + BPF_VECTOR, CALO_SCALAR),
}

# bins in true electron energy for the response tables
RESP_EDGES = np.round(np.concatenate([np.arange(0.2, 1.5, 0.05), [1.5, 2.0, 3.0, 5.0]]), 4)
FINE_EDGES = np.round(np.arange(0.0, 1.5001, 0.05), 4)
SUMMARY_RANGE = (0.3, 1.5)

# ---- sensitivity: tech note (sarahTechNote.pdf Table 19 and eq. 28, 1.38e21 POT) ----
TN_NORM = {"sm": 729.51, "oth": 92.93, "mec": 14.14, "sig": 68.11}
TN_SIGMA_A = 31.05      # labelled sigma_flux in the text under eq. 28 (det in Fig. 20)
TN_SIGMA_B = 77.58      # labelled sigma_det in the text under eq. 28 (flux in Fig. 20)
Z90 = 1.2816            # one-sided 90 % CL, as in the tech note
FIT_EDGES = np.array([0.0, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf])
SAMPLE_COMPONENT = {0: "sm", 1: "oth", 2: "mec"}   # sampleID -> background component

# ---- magnetic-moment weight: port of NuMagMomentAna/Vars/NuoneWeights.cxx (kNuMM_NT) ----
M_E = 0.51099895e-3
_PI = 3.14159265
G_F = 1.166379
ALPHA = 0.00729735257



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

def sm_xsec(nu_e, el_e, pdg=14):
    """StandardModelXSec(NuE, ElE, pdg) of NuoneWeights.cxx (vectorised; ElE = total energy)."""
    nu_e = np.asarray(nu_e, dtype=float)
    el_e = np.asarray(el_e, dtype=float)
    pdg = np.broadcast_to(np.asarray(pdg), nu_e.shape)
    g_v = np.full(nu_e.shape, 2 * 0.2313 - 0.5)
    g_a = np.full(nu_e.shape, -0.5)
    g_v = np.where(pdg == 12, 2 * 0.2313 + 0.5, g_v)
    g_a = np.where(pdg == 12, 0.5, g_a)
    g_v = np.where(pdg == -12, 2 * 0.2313 + 0.5, g_v)
    g_a = np.where(pdg == -14, 0.5, g_a)
    t = el_e - M_E
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = ((g_v + g_a) ** 2 + (g_v - g_a) ** 2 * (1 - t / nu_e) ** 2
                 + (g_a ** 2 - g_v ** 2) * M_E * t / nu_e ** 2)
    return G_F ** 2 * 1e-10 * M_E / (2 * _PI) * terms


def mm_xsec(nu_e, el_e, mu=1e-9):
    """MagneticMomentXSec(NuE, ElE, NuMM) of NuoneWeights.cxx."""
    t = np.asarray(el_e, dtype=float) - M_E
    with np.errstate(divide="ignore", invalid="ignore"):
        return _PI * ALPHA ** 2 / M_E ** 2 * (1 / t - 1 / np.asarray(nu_e, dtype=float)) * mu ** 2


def knumm(nu_e, el_e, pdg=14):
    """kNuMM_NT weight (MM / SM cross-section ratio at mu = 1e-9 muB) for nu-e elastic events.
    0 above the kinematic limit T > 2E^2/(2E+m_e) or where the SM term is <= 0. The trimmed CSVs
    have no nuPdg, so the default is nu_mu (FHC)."""
    nu_e = np.asarray(nu_e, dtype=float)
    el_e = np.asarray(el_e, dtype=float)
    sm = sm_xsec(nu_e, el_e, pdg)
    mm = mm_xsec(nu_e, el_e)
    t = el_e - M_E
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (nu_e > 0) & (t > 0) & (t <= 2 * nu_e ** 2 / (2 * nu_e + M_E)) & (sm > 0)
        w = np.where(ok, mm / np.where(sm > 0, sm, 1.0), 0.0)
    return np.where(np.isfinite(w), w, 0.0)


# ------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------
def _pl():
    import polars as pl
    return pl


def csv_header(path):
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


def scalar_columns(header):
    """Columns before the per-prong lists (cols 1-29 of the extractor schema)."""
    return [c for c in header if not c.startswith("png.")]


def expand(patterns):
    files = []
    for p in patterns or []:
        files.extend(sorted(glob.glob(p)))
    return files


def model_label(model_dir):
    with open(os.path.join(model_dir, "input.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("variant") or os.path.basename(os.path.normpath(model_dir)), cfg


def scale_vector_string(s, factor):
    """'1,2.5' * 1.05 -> '1.05,2.625'. Anything that is not a non-empty string is returned as is,
    so Predictor still turns it into [0] exactly as it would without scaling."""
    if not isinstance(s, str) or not s:
        return s
    return ",".join(format(float(x) * factor, ".7g") for x in s.split(","))


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", path)


def binned_quantiles(x, values, edges, w=None, min_count=20):
    """Per bin of x: n, median, IQR/2 of values (optionally weighted)."""
    idx = np.digitize(x, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        sel = idx == b
        n = int(sel.sum())
        r = {"bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]), "n": n,
             "median": np.nan, "iqr2": np.nan}
        if n >= min_count:
            q = wpercentile(values[sel], [25, 50, 75], None if w is None else w[sel])
            r.update({"median": float(q[1]), "iqr2": float(0.5 * (q[2] - q[0]))})
        rows.append(r)
    return rows


def _summary(rows, lo=SUMMARY_RANGE[0], hi=SUMMARY_RANGE[1]):
    sel = [r for r in rows if r["bin_lo"] >= lo - 1e-9 and r["bin_hi"] <= hi + 1e-9
           and np.isfinite(r["median"])]
    if not sel:
        return {"mean_R": np.nan, "nonuniformity": np.nan, "mean_spread": np.nan, "n_bins": 0}
    med = np.array([r["median"] for r in sel])
    return {"mean_R": float(med.mean()), "nonuniformity": float(med.max() - med.min()),
            "mean_spread": float(np.mean([r["iqr2"] for r in sel])), "n_bins": len(sel)}


# ------------------------------------------------------------------------------------------
# testkeys
# ------------------------------------------------------------------------------------------
def _model_test_keys(model_dir):
    pl = _pl()
    label, cfg = model_label(model_dir)
    j = list(cfg["target"]).index(TARGET)
    res = np.load(os.path.join(model_dir, "result.npz"))
    ev = pl.read_parquet(os.path.join(model_dir, "test_eval_columns.parquet"),
                         columns=KEY + ["shwCalE", "nueRecoE", "passAnaFull"])
    if ev.height != res["trueval"].shape[0]:
        raise SystemExit(f"{model_dir}: eval columns and result.npz differ in length")
    df = ev.with_columns([pl.col(c).round(0).cast(pl.Int64) for c in KEY]).with_columns(
        pl.col("shwCalE").cast(pl.Float64), pl.col("nueRecoE").cast(pl.Float64),
        pl.col("passAnaFull").cast(pl.Float64),
        pl.Series("trueLepE", res["trueval"][:, j].astype(np.float64)),
        pl.Series(f"test_row_{label}", np.arange(ev.height, dtype=np.int64)))
    return label, df


def cmd_testkeys(a):
    pl = _pl()
    os.makedirs(a.out, exist_ok=True)
    label0, base = _model_test_keys(a.model_dirs[0])
    report = {"defining_model": a.model_dirs[0], "label": label0, "n_test": base.height, "models": {}}
    for md in a.model_dirs[1:]:
        label, df = _model_test_keys(md)
        cand = df.select(KEY + ["shwCalE", "trueLepE", f"test_row_{label}"]).join(
            base.select(KEY + ["shwCalE", "trueLepE", f"test_row_{label0}"]),
            on=KEY, how="inner", suffix="_b")
        cand = cand.filter(_close("shwCalE", "shwCalE_b") & _close("trueLepE", "trueLepE_b"))
        cand = cand.filter((pl.len().over(f"test_row_{label}") == 1)
                           & (pl.len().over(f"test_row_{label0}") == 1))
        base = base.join(cand.select(f"test_row_{label0}", f"test_row_{label}"),
                         on=f"test_row_{label0}", how="left").with_columns(
            pl.col(f"test_row_{label}").fill_null(-1))
        frac = cand.height / max(df.height, 1)
        report["models"][label] = {"model_dir": md, "n_test": df.height, "matched_to_defining": cand.height,
                                   "fraction_matched": frac,
                                   "identical_split": df.height == base.height and frac == 1.0}
        print(f"{label}: {df.height} test rows, {cand.height} ({100 * frac:.3f} %) found in {label0}'s test split")
        if frac < 0.999:
            print(f"WARNING: {label}'s test split is not a subset of {label0}'s; its closure and "
                  f"response numbers only cover the matched part")
    path = os.path.join(a.out, "testkeys.parquet")
    base.write_parquet(path)
    print("wrote", path)
    write_json(os.path.join(a.out, "testkeys_report.json"), report)


def _close(a_col, b_col, rel=REL_TOL, abs_tol=ABS_TOL):
    pl = _pl()
    return (pl.col(a_col) - pl.col(b_col)).abs() <= abs_tol + rel * pl.col(b_col).abs()


# ------------------------------------------------------------------------------------------
# build
# ------------------------------------------------------------------------------------------
def read_scalar_rows(files, variant, keep_runsub=None, keep_keys=None):
    """Scalar columns of all files as one frame (+ file_id, row_idx, tkey, variant).
    keep_runsub / keep_keys: optional frames to semi-join on per file (saves memory)."""
    pl = _pl()
    hdr = csv_header(files[0])
    cols = scalar_columns(hdr)
    frames, counts = [], []
    for fid, f in enumerate(files):
        if csv_header(f) != hdr:
            raise SystemExit(f"header of {f} differs from {files[0]}")
        df = pl.read_csv(f, columns=cols, infer_schema_length=0)
        df = df.with_row_index("row_idx").with_columns(
            pl.lit(fid).cast(pl.Int32).alias("file_id"),
            pl.concat_str([pl.col(c) for c in TRUTH_KEY], separator="|").alias("tkey"))
        casts = []
        for c in cols:
            if c in INT_COLS:
                casts.append(pl.col(c).cast(pl.Float64, strict=False).round(0).cast(pl.Int64))
            else:
                casts.append(pl.col(c).cast(pl.Float64, strict=False))
        df = df.with_columns(casts).with_columns(pl.col("row_idx").cast(pl.Int64))
        if keep_runsub is not None:
            df = df.join(keep_runsub, on=["run", "subrun"], how="semi")
        counts.append(df.group_by(["run", "subrun"]).agg(pl.len().alias("n_rows")))
        if keep_keys is not None:
            df = df.join(keep_keys, on=KEY, how="semi")
        frames.append(df)
        if (fid + 1) % 50 == 0:
            print(f"  {variant}: read {fid + 1}/{len(files)} files", flush=True)
    out = pl.concat(frames, how="vertical") if frames else None
    # rows per run/subrun before the key restriction (denominator of the test-split fraction)
    runsub_counts = pl.concat(counts).group_by(["run", "subrun"]).agg(pl.col("n_rows").sum())
    return out.with_columns(pl.lit(variant).alias("variant")), hdr, runsub_counts


def read_runsub_file(path):
    pl = _pl()
    runs, subs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.replace(",", " ").split()
            if len(p) >= 2:
                runs.append(int(p[0]))
                subs.append(int(p[1]))
    return pl.DataFrame({"run": runs, "subrun": subs}, schema={"run": pl.Int64, "subrun": pl.Int64})


def cmd_build(a):
    pl = _pl()
    os.makedirs(a.out, exist_ok=True)
    files = {v: expand(getattr(a, v)) for v in VARIANTS}
    for v in VARIANTS:
        if a.max_files:
            files[v] = files[v][: a.max_files]
        if not files[v]:
            raise SystemExit(f"no files for {v}")
    hdrs = {v: csv_header(files[v][0]) for v in VARIANTS}
    if not (hdrs["nominal"] == hdrs["calibup"] == hdrs["calibdown"]):
        raise SystemExit("nominal and shifted CSV headers differ")
    report = {"sample": a.sample, "mode": "testkeys" if a.testkeys else "all",
              "files": {v: len(files[v]) for v in VARIANTS}}

    keep_runsub = read_runsub_file(a.subruns) if a.subruns else None
    tk = None
    if a.testkeys:
        tk = pl.read_parquet(a.testkeys)
    tables, runsub_counts = {}, {}
    for v in VARIANTS:
        print(f"reading {v}: {len(files[v])} files", flush=True)
        tables[v], _, runsub_counts[v] = read_scalar_rows(
            files[v], v,
            keep_runsub=keep_runsub if v == "nominal" else None,
            keep_keys=tk.select(KEY).unique() if (tk is not None and v == "nominal") else None)
        report.setdefault("rows_read", {})[v] = tables[v].height

    # common run/subruns of the three variants (batch-2-only shifted nd_bg, failed jobs, pilots)
    rs = [runsub_counts[v].select("run", "subrun").unique() for v in VARIANTS]
    common = rs[0].join(rs[1], on=["run", "subrun"], how="inner").join(rs[2], on=["run", "subrun"], how="inner")
    report["run_subruns"] = {**{v: rs[i].height for i, v in enumerate(VARIANTS)}, "common": common.height}
    for v in VARIANTS:
        tables[v] = tables[v].join(common, on=["run", "subrun"], how="semi")
    report["rows_common_runsub"] = {v: tables[v].height for v in VARIANTS}

    nom = tables["nominal"]
    if tk is not None:
        row_cols = [c for c in tk.columns if c.startswith("test_row_")]
        right = tk.select(KEY + ["shwCalE", "trueLepE"] + row_cols).rename(
            {"shwCalE": "tk_shwCalE", "trueLepE": "tk_trueLepE"})
        cand = nom.join(right, on=KEY, how="inner")
        n_keyonly = cand.height
        cand = cand.filter(_close("shwCalE", "tk_shwCalE") & _close("trueLepE", "tk_trueLepE"))
        n_tol = cand.height
        cand = cand.filter((pl.len().over(["file_id", "row_idx"]) == 1)
                           & (pl.len().over(row_cols[0]) == 1))
        nom = cand.drop("tk_shwCalE", "tk_trueLepE")
        n_nom_all = int(runsub_counts["nominal"].join(common, on=["run", "subrun"], how="semi")["n_rows"].sum())
        report["testsplit"] = {
            "nominal_rows_in_common_runsub": n_nom_all,
            "key_matches": n_keyonly, "within_tolerance": n_tol, "one_to_one": nom.height,
            "fraction_of_nominal": nom.height / max(n_nom_all, 1),
            "note": "expect ~0.20 (the models' test split is 20 % of the same events)"}
        print(f"test split: {nom.height} nominal rows "
              f"({100 * report['testsplit']['fraction_of_nominal']:.1f} % of nominal; expect ~20 %)")

    # unique truth keys per variant
    dup = {}
    for v in VARIANTS:
        t = nom if v == "nominal" else tables[v]
        before = t.height
        t = t.filter(pl.len().over("tkey") == 1)
        dup[v] = before - t.height
        if v == "nominal":
            nom = t
        else:
            tables[v] = t
    report["dropped_duplicate_truth_key"] = dup

    nom = nom.with_row_index("match_id").with_columns(pl.col("match_id").cast(pl.Int64))
    twins = {}
    for s in SHIFTS:
        t = tables[s].join(nom.select("tkey", "match_id"), on="tkey", how="left")
        n_unmatched = int(t["match_id"].null_count())
        if tk is not None:
            t = t.filter(pl.col("match_id").is_not_null())
        t = t.with_columns(pl.col("match_id").fill_null(-1))
        tables[s] = t
        twins[s] = set(t.filter(pl.col("match_id") >= 0)["match_id"].to_list())
        report.setdefault("matching", {})[s] = {
            "shifted_rows": t.height + (n_unmatched if tk is not None else 0),
            "matched": len(twins[s]), "shifted_without_nominal_twin": n_unmatched,
            "nominal_without_twin": nom.height - len(twins[s]),
            "fraction_of_nominal_matched": len(twins[s]) / max(nom.height, 1)}
        print(f"{s}: {len(twins[s])} of {nom.height} nominal rows have a twin "
              f"({100 * len(twins[s]) / max(nom.height, 1):.1f} %); {n_unmatched} shifted rows without twin")
    nom = nom.with_columns(*[pl.col("match_id").is_in(list(twins[s])).alias(f"has_{s}") for s in SHIFTS])

    # keep slices that pass the preselection in at least one variant (or everything)
    full = pl.concat([nom, tables["calibup"], tables["calibdown"]], how="diagonal")
    if a.keep == "presel_any":
        ids = full.filter((pl.col("passAnaPresel") > 0.5) & (pl.col("match_id") >= 0))["match_id"].unique()
        full = full.filter(pl.col("match_id").is_in(ids.to_list())
                           | ((pl.col("match_id") < 0) & (pl.col("passAnaPresel") > 0.5)))
    full = full.with_columns(pl.lit(a.sample).alias("sample"))
    for c in [c for c in full.columns if c.startswith("test_row_")] + ["has_calibup", "has_calibdown"]:
        if c in full.columns:
            full = full.with_columns(pl.col(c).fill_null(-1 if c.startswith("test_row_") else False))
    report["table_rows"] = {v: full.filter(pl.col("variant") == v).height for v in VARIANTS}
    report["passAnaFull_rows"] = {v: full.filter((pl.col("variant") == v) & (pl.col("passAnaFull") > 0.5)).height
                                  for v in VARIANTS}
    tpath = os.path.join(a.out, f"table_{a.sample}.parquet")
    full.write_parquet(tpath)
    print("wrote", tpath)

    if a.csv:
        report["csv"] = {}
        extra = ["match_id"] + [c for c in full.columns if c.startswith("test_row_")]
        for v in VARIANTS:
            path = os.path.join(a.out, f"eval_{a.sample}_{v}.csv")
            sel = full.filter(pl.col("variant") == v).select(["file_id", "row_idx"] + extra)
            n = _write_eval_csv(files[v], sel, hdrs[v], extra, path, overwrite=a.overwrite)
            report["csv"][v] = {"path": path, "rows": n}
    write_json(os.path.join(a.out, f"build_report_{a.sample}.json"), report)


def _write_eval_csv(files, sel, header, extra, path, overwrite=False):
    """Copy the selected rows (file_id, row_idx) of the source CSVs, full columns, + extra.

    Written to <path>.tmp and renamed at the end, so an interrupted build never leaves a
    partial CSV under the final name. An existing CSV is replaced only with overwrite=True
    (build --overwrite): it may come from another build (other test keys, other inputs)."""
    pl = _pl()
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"{path} exists; will not overwrite (pass --overwrite to replace it)")
    tmp = path + ".tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8", newline="") as out:
        out.write(",".join(header + extra) + "\n")
        for fid, f in enumerate(files):
            s = sel.filter(pl.col("file_id") == fid).drop("file_id")
            if s.height == 0:
                continue
            df = pl.read_csv(f, infer_schema_length=0).with_row_index("row_idx").with_columns(
                pl.col("row_idx").cast(pl.Int64))
            df = df.join(s, on="row_idx", how="inner").drop("row_idx").select(header + extra)
            out.write(df.write_csv(include_header=False))
            n += df.height
    os.replace(tmp, path)
    print(f"wrote {path} ({n} rows)")
    return n


# ------------------------------------------------------------------------------------------
# infer (torch)
# ------------------------------------------------------------------------------------------
BOOK = ["match_id", "sampleID", "run", "subrun", "evt", "subevt", "trueE", "trueLepE",
        "passAnaPresel", "passAnaFull", "fluxWgt", "xsecWgt", "isNuoneSig", "shwCalE",
        "nueRecoLepE", "nueRecoE", "vtxE", "theta", "shwEFrac", "gap"]


def scale_inputs(df, factor, scale_set):
    vec, sca = SCALE_SETS[scale_set]
    for c in vec:
        if c in df.columns:
            df[c] = df[c].map(lambda s, f=factor: scale_vector_string(s, f))
    for c in sca:
        if c in df.columns:
            df[c] = df[c].astype(float) * factor
    return df


def cmd_infer(a):
    import pandas as pd
    pl = _pl()
    label, cfg = model_label(a.model_dir)
    j = list(cfg["target"]).index(TARGET)
    df = pd.read_csv(a.csv, dtype={c: str for c in cfg["vector"]})
    print(f"{a.csv}: {len(df)} rows")
    if a.scale != 1.0:
        scale_inputs(df, a.scale, a.scale_set)
        print(f"scaled the '{a.scale_set}' inputs by {a.scale}")
    from transformer_ee.inference.pred import Predictor
    pred = Predictor(a.model_dir, df, device=a.device, num_workers=a.num_workers).go()[:, j]
    out = {c: df[c].to_numpy() for c in BOOK + [c for c in df.columns if c.startswith("test_row_")]
           if c in df.columns}
    out["pred"] = np.asarray(pred, dtype=np.float64)
    stem = os.path.splitext(os.path.basename(a.csv))[0]
    if a.scale != 1.0:
        stem += f"__{a.scale_set}_{a.scale:g}"
    odir = os.path.join(a.out, "pred", label)
    os.makedirs(odir, exist_ok=True)
    path = os.path.join(odir, stem + ".parquet")
    pl.DataFrame(out).write_parquet(path)
    print("wrote", path)


# ------------------------------------------------------------------------------------------
# closure
# ------------------------------------------------------------------------------------------
def cmd_closure(a):
    pl = _pl()
    label, cfg = model_label(a.model_dir)
    j = list(cfg["target"]).index(TARGET)
    res = np.load(os.path.join(a.model_dir, "result.npz"))
    p = pl.read_parquet(a.pred)
    col = f"test_row_{label}"
    if col not in p.columns:
        raise SystemExit(f"{a.pred} has no {col}: build with the testkeys of this model")
    p = p.filter(pl.col(col) >= 0)
    rows = p[col].to_numpy().astype(np.int64)
    ref = res["prediction"][rows, j].astype(np.float64)
    ref_true = res["trueval"][rows, j].astype(np.float64)
    new = p["pred"].to_numpy()
    rel = np.abs(new - ref) / np.maximum(np.abs(ref), 1e-6)
    true_ok = np.abs(p["trueLepE"].to_numpy() - ref_true) <= ABS_TOL + REL_TOL * np.abs(ref_true)
    rep = {"model": label, "n": int(len(rows)), "frac_rel_lt_1e-4": float(np.mean(rel < 1e-4)) if len(rows) else 0.0,
           "frac_rel_lt_1e-3": float(np.mean(rel < 1e-3)) if len(rows) else 0.0,
           "max_rel": float(rel.max()) if len(rows) else np.nan,
           "median_rel": float(np.median(rel)) if len(rows) else np.nan,
           "frac_trueLepE_consistent": float(np.mean(true_ok)) if len(rows) else 0.0}
    rep["pass"] = bool(rep["n"] > 0 and rep["frac_rel_lt_1e-4"] >= 0.999 and rep["frac_trueLepE_consistent"] >= 0.999)
    os.makedirs(a.out, exist_ok=True)
    write_json(os.path.join(a.out, f"closure_{label}.json"), rep)
    print(json.dumps(rep, indent=2))
    if not rep["pass"]:
        print("CLOSURE FAILED: the inference path does not reproduce the training job's test predictions. "
              "Stop here; do not interpret calibration responses until this is understood.")
        sys.exit(1)


# ------------------------------------------------------------------------------------------
# shared loading for response / cutflow / sensitivity
# ------------------------------------------------------------------------------------------
def _sample_of(table_path, table):
    if "sample" in table.columns and table.height:
        return table["sample"][0]
    b = os.path.basename(table_path)
    return b[len("table_"):-len(".parquet")] if b.startswith("table_") else b


def attach_preds(table, sample, pred_dirs):
    """Adds pred_<label> columns (per variant, by match_id; unmatched shifted rows by key)."""
    pl = _pl()
    labels = []
    for d in pred_dirs or []:
        label = os.path.basename(os.path.normpath(d))
        parts = []
        for v in VARIANTS:
            f = os.path.join(d, f"eval_{sample}_{v}.parquet")
            if not os.path.exists(f):
                print(f"  {label}: no {f}; its {v} predictions are missing")
                continue
            p = pl.read_parquet(f).select(
                pl.col("match_id").cast(pl.Int64), pl.col("run").cast(pl.Int64),
                pl.col("subrun").cast(pl.Int64), pl.col("evt").cast(pl.Int64),
                pl.col("subevt").cast(pl.Int64), pl.col("pred").alias(f"pred_{label}"))
            parts.append(p.with_columns(pl.lit(v).alias("variant")))
        if not parts:
            continue
        p = pl.concat(parts)
        matched = p.filter(pl.col("match_id") >= 0).select("variant", "match_id", f"pred_{label}")
        unmatched = p.filter(pl.col("match_id") < 0).drop("match_id")
        t_m = table.filter(pl.col("match_id") >= 0).join(matched, on=["variant", "match_id"], how="left")
        t_u = table.filter(pl.col("match_id") < 0)
        if t_u.height:
            unmatched = unmatched.filter(pl.len().over(["variant"] + KEY) == 1)
            t_u = t_u.join(unmatched, on=["variant"] + KEY, how="left")
        table = pl.concat([t_m, t_u], how="diagonal")
        labels.append(label)
    return table, labels


def _variant(table, v):
    pl = _pl()
    return table.filter(pl.col("variant") == v)


def _np(df, col):
    return df[col].to_numpy().astype(np.float64)


def _cvw(df):
    w = _np(df, "fluxWgt") * _np(df, "xsecWgt") if ("fluxWgt" in df.columns and "xsecWgt" in df.columns) \
        else np.ones(df.height)
    return np.where(np.isfinite(w) & (w > 0), w, 0.0)


def _pairs(table, shift, cols):
    """Nominal rows joined with their `shift` twin: columns <c> (nominal) and <c>_s (shifted)."""
    pl = _pl()
    nom = _variant(table, "nominal").select(["match_id"] + cols)
    sh = _variant(table, shift).filter(pl.col("match_id") >= 0).select(["match_id"] + cols)
    return nom.join(sh, on="match_id", how="inner", suffix="_s")


# ------------------------------------------------------------------------------------------
# response
# ------------------------------------------------------------------------------------------
def cmd_response(a):
    pl = _pl()
    os.makedirs(a.out, exist_ok=True)
    table = pl.read_parquet(a.table)
    sample = _sample_of(a.table, table)
    table, labels = attach_preds(table, sample, a.pred_dir)
    ests = ["shwCalE", "nueRecoLepE"] + [f"pred_{l}" for l in labels]
    base_cols = [TARGET, "passAnaFull", "passAnaPresel", "fluxWgt", "xsecWgt"]
    base_cols = [c for c in base_cols if c in table.columns]
    summary = {"sample": sample, "models": labels, "matched": {}, "synthetic": {}, "migration": {}}

    # (a) event-matched response
    rows = []
    for s in SHIFTS:
        pr = _pairs(table, s, base_cols + ests)
        sel_base = (pr["passAnaFull"] > 0.5) & (pr[TARGET] > 0)
        pr = pr.filter(sel_base)
        t = _np(pr, TARGET)
        w = _cvw(pr)
        for e in ests:
            en, es = _np(pr, e), _np(pr, e + "_s")
            ok = np.isfinite(en) & np.isfinite(es) & (en > 0)
            if ok.sum() == 0:
                continue
            rho = 100.0 * (es[ok] / en[ok] - 1.0)
            for wname, ww in (("none", None), ("cvw", w[ok])):
                br = binned_quantiles(t[ok], rho, RESP_EDGES, ww)
                for r in br:
                    rows.append({"shift": s, "estimator": e, "weighting": wname, **r})
                if wname == "none":
                    summary["matched"].setdefault(s, {})[e] = _summary(br)
    for s in SHIFTS:
        ref = summary["matched"].get(s, {}).get("shwCalE", {}).get("mean_R", np.nan)
        for e, sm in summary["matched"].get(s, {}).items():
            sm["r_vs_shwCalE"] = sm["mean_R"] / ref if ref and np.isfinite(ref) else np.nan
    if rows:
        pl.DataFrame(rows).write_csv(os.path.join(a.out, f"response_matched_{sample}.csv"))

    # synthetic shifts: pred on scaled nominal inputs vs pred on nominal, same events
    srows = []
    for d in a.pred_dir or []:
        label = os.path.basename(os.path.normpath(d))
        nomf = os.path.join(d, f"eval_{sample}_nominal.parquet")
        if not os.path.exists(nomf):
            continue
        pn = pl.read_parquet(nomf).select("match_id", TARGET, "passAnaFull", "pred")
        for f in sorted(glob.glob(os.path.join(d, f"eval_{sample}_nominal__*.parquet"))):
            tag = os.path.basename(f)[len(f"eval_{sample}_nominal__"):-len(".parquet")]
            ps = pl.read_parquet(f).select("match_id", pl.col("pred").alias("pred_s"))
            pr = pn.join(ps, on="match_id", how="inner").filter((pl.col("passAnaFull") > 0.5) & (pl.col(TARGET) > 0))
            en, es = _np(pr, "pred"), _np(pr, "pred_s")
            ok = np.isfinite(en) & np.isfinite(es) & (en > 0)
            br = binned_quantiles(_np(pr, TARGET)[ok], 100.0 * (es[ok] / en[ok] - 1.0), RESP_EDGES)
            for r in br:
                srows.append({"model": label, "scaling": tag, **r})
            try:
                factor = float(tag.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                factor = np.nan
            sm = _summary(br)
            sm["r_vs_input_scale"] = sm["mean_R"] / (100.0 * (factor - 1.0)) if np.isfinite(factor) and factor != 1 else np.nan
            summary["synthetic"].setdefault(label, {})[tag] = sm
    if srows:
        pl.DataFrame(srows).write_csv(os.path.join(a.out, f"response_synthetic_{sample}.csv"))

    # (b) population view per variant (own passAnaFull), calibrated shwCalE with nominal k
    nomv = _variant(table, "nominal")
    good_n = (nomv["passAnaFull"] > 0.5) & (nomv[TARGET] > 0)
    k = calibration_factor(_np(nomv, TARGET), _np(nomv, "shwCalE"), good_n.to_numpy())
    summary["shwCalE_calibration_k"] = k
    prow = []
    for v in VARIANTS:
        tv = _variant(table, v).filter((pl.col("passAnaFull") > 0.5) & (pl.col(TARGET) > 0))
        t = _np(tv, TARGET)
        ests_v = {e: _np(tv, e) for e in ests}
        if np.isfinite(k):
            ests_v["shwCalE_calib"] = _np(tv, "shwCalE") / k
        for e, est in ests_v.items():
            ok = np.isfinite(est)
            for r in binned_stats(t[ok], est[ok], FINE_EDGES):
                prow.append({"variant": v, "estimator": e, **r})
    pl.DataFrame(prow).write_csv(os.path.join(a.out, f"population_{sample}.csv"))

    # (c) selection migration on matched twins (estimator independent)
    for s in SHIFTS:
        pr = _pairs(table, s, base_cols)
        pn, ps = pr["passAnaFull"].to_numpy() > 0.5, pr["passAnaFull_s"].to_numpy() > 0.5
        w = _cvw(pr)
        tot_n = {v: float(_cvw(_variant(table, v).filter(pl.col("passAnaFull") > 0.5)).sum()) for v in VARIANTS}
        summary["migration"][s] = {
            "pairs": pr.height, "nominal_pass": int(pn.sum()), "shift_pass": int(ps.sum()),
            "lost": int((pn & ~ps).sum()), "gained": int((~pn & ps).sum()),
            "lost_frac": float((pn & ~ps).sum() / max(pn.sum(), 1)),
            "gained_frac": float((~pn & ps).sum() / max(pn.sum(), 1)),
            "net_frac_cvw": float((w[ps].sum() - w[pn].sum()) / max(w[pn].sum(), 1e-12)),
            "net_frac_table_cvw": (tot_n[s] - tot_n["nominal"]) / tot_n["nominal"] if tot_n["nominal"] else np.nan,
        }
    write_json(os.path.join(a.out, f"response_summary_{sample}.json"), summary)
    _response_figure(a.out, sample, rows)
    _print_response(summary)


def _print_response(summary):
    print(f"\n== response, sample {summary['sample']} (passAnaFull, true 0.3-1.5 GeV) ==")
    for s, d in summary["matched"].items():
        for e, sm in d.items():
            print(f"  {s:9s} {e:28s} R = {sm['mean_R']:+6.2f} %  (r vs shwCalE {sm.get('r_vs_shwCalE', np.nan):5.2f}) "
                  f"non-uniformity {sm['nonuniformity']:5.2f} %  spread {sm['mean_spread']:5.2f} %")
    for m, d in summary["synthetic"].items():
        for tag, sm in d.items():
            print(f"  synthetic {m:20s} {tag:16s} R = {sm['mean_R']:+6.2f} %  (gain {sm['r_vs_input_scale']:5.2f}) "
                  f"non-uniformity {sm['nonuniformity']:5.2f} %")
    for s, d in summary["migration"].items():
        print(f"  migration {s}: lost {100 * d['lost_frac']:.2f} %, gained {100 * d['gained_frac']:.2f} %, "
              f"net (cv-weighted, matched) {100 * d['net_frac_cvw']:+.2f} %, net (whole table) {100 * d['net_frac_table_cvw']:+.2f} %")


def _response_figure(out, sample, rows):
    if not rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, s in zip(axes, SHIFTS):
        ests = sorted({r["estimator"] for r in rows if r["shift"] == s})
        for k, e in enumerate(ests):
            sub = [r for r in rows if r["shift"] == s and r["estimator"] == e and r["weighting"] == "none"]
            c = np.array([0.5 * (r["bin_lo"] + r["bin_hi"]) for r in sub])
            m = np.array([r["median"] for r in sub])
            q = np.array([r["iqr2"] for r in sub])
            ax.errorbar(c, m, yerr=q, fmt="o-", ms=3, lw=1, capsize=0, color=_nova_colour(e, k), label=e)
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_title(f"{sample}: {s}, matched twins, nominal passAnaFull")
        ax.set_xlabel("true trueLepE [GeV]")
        ax.set_xlim(0.2, 2.0)
        ax.grid(True, ls=":", lw=0.5)
    axes[0].set_ylabel("median of E(shift)/E(nominal) - 1 [%], bars = IQR/2")
    axes[0].legend(fontsize="small")
    fig.tight_layout()
    path = os.path.join(out, f"response_{sample}.png")
    fig.savefig(path, dpi=140, transparent=True)
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------------------------------
# cutflow
# ------------------------------------------------------------------------------------------
CUTS = {
    "window": lambda d: (d["shwCalE"] > 0.3) & (d["shwCalE"] < 5.0),
    "etheta2": lambda d: d["shwCalE"] * d["theta"] ** 2 < 0.005,
    "vtxE": lambda d: d["vtxE"] < 0.016,
    "shwEFrac": lambda d: d["shwEFrac"] > 0.8,
    "gap": lambda d: d["gap"] < 10.0,
}
PRESEL_CUTS = ("window", "vtxE", "shwEFrac", "gap")


def eval_cuts(cols):
    return {name: np.asarray(f(cols), dtype=bool) for name, f in CUTS.items()}


def attribute_flips(cuts_n, cuts_s, flipped):
    """For each flipped event, the '+'-joined names of the recomputable cuts that changed, or
    'none (CNN/nCell/longestProng/nPlane)'."""
    names = list(CUTS)
    labels = []
    for i in np.flatnonzero(flipped):
        ch = [n for n in names if cuts_n[n][i] != cuts_s[n][i]]
        labels.append("+".join(ch) if ch else "none (CNN/nCell/longestProng/nPlane)")
    return labels


def cmd_cutflow(a):
    pl = _pl()
    os.makedirs(a.out, exist_ok=True)
    table = pl.read_parquet(a.table)
    sample = _sample_of(a.table, table)
    cols = ["shwCalE", "theta", "vtxE", "shwEFrac", "gap", "passAnaFull", "passAnaPresel", TARGET,
            "fluxWgt", "xsecWgt"]
    cols = [c for c in cols if c in table.columns]
    rep = {"sample": sample, "closure": {}, "flips": {}}
    # closure: every passAnaFull (passAnaPresel) row must pass the recomputable cuts
    for v in VARIANTS:
        tv = _variant(table, v)
        d = {c: _np(tv, c) for c in cols}
        cuts = eval_cuts(d)
        full = d["passAnaFull"] > 0.5
        pre = d["passAnaPresel"] > 0.5
        rep["closure"][v] = {
            "passAnaFull_rows": int(full.sum()),
            **{f"passAnaFull_failing_{n}": int((full & ~cuts[n]).sum()) for n in CUTS},
            **{f"passAnaPresel_failing_{n}": int((pre & ~cuts[n]).sum()) for n in PRESEL_CUTS},
        }
    bad = sum(v for d in rep["closure"].values() for k, v in d.items() if "failing" in k)
    rep["closure_ok"] = bad == 0
    if bad:
        print(f"WARNING: cutflow closure: {bad} selected rows fail a recomputed cut; the cut definitions "
              f"(e.g. theta units) do not match the extractor. See cutflow_{sample}.json.")
    rows = []
    for s in SHIFTS:
        pr = _pairs(table, s, cols)
        dn = {c: _np(pr, c) for c in cols}
        ds = {c: _np(pr, c + "_s") for c in cols}
        cn, cs = eval_cuts(dn), eval_cuts(ds)
        w = _cvw(pr)
        for flag in ("passAnaFull", "passAnaPresel"):
            pn, ps = dn[flag] > 0.5, ds[flag] > 0.5
            for direction, fl in (("lost", pn & ~ps), ("gained", ~pn & ps)):
                labels = attribute_flips(cn, cs, fl)
                wf = w[fl]
                tot_w = w[pn].sum()
                tot_n = int(pn.sum())
                uniq = sorted(set(labels))
                for u in uniq:
                    m = np.array([l == u for l in labels])
                    rows.append({"shift": s, "flag": flag, "direction": direction, "cuts_changed": u,
                                 "n": int(m.sum()), "frac_of_nominal_pass": m.sum() / max(tot_n, 1),
                                 "frac_cvw": float(wf[m].sum() / tot_w) if tot_w > 0 else np.nan})
                rep["flips"].setdefault(s, {}).setdefault(flag, {})[direction] = {
                    "n": int(fl.sum()), "frac_of_nominal_pass": float(fl.sum() / max(tot_n, 1))}
    pl.DataFrame(rows).write_csv(os.path.join(a.out, f"cutflow_{sample}.csv"))
    write_json(os.path.join(a.out, f"cutflow_{sample}.json"), rep)
    print(f"\n== cutflow, sample {sample}: passAnaFull flips by the recomputable cut that changed ==")
    for r in sorted([r for r in rows if r["flag"] == "passAnaFull"], key=lambda r: (r["shift"], r["direction"], -r["n"])):
        print(f"  {r['shift']:9s} {r['direction']:6s} {r['cuts_changed']:40s} n={r['n']:7d}  "
              f"{100 * r['frac_of_nominal_pass']:6.2f} % of nominal passAnaFull")


# ------------------------------------------------------------------------------------------
# sensitivity
# ------------------------------------------------------------------------------------------
def mu90(S, V):
    """Asimov 90 % CL on mu (units of 1e-9 muB) for signal S(mu) = mu^2 S and covariance V:
    dchi2 = mu^4 S^T V^-1 S = Z90^2. One bin: mu90 = sqrt(Z90 sigma / S) (tech note eq. 28)."""
    S = np.asarray(S, dtype=float)
    V = np.asarray(V, dtype=float)
    keep = (np.diag(V) > 0) | (S > 0)
    S, V = S[keep], V[np.ix_(keep, keep)]
    q = float(S @ np.linalg.solve(V, S))
    return (Z90 ** 2 / q) ** 0.25 if q > 0 else np.inf


def counting_mu90(S, B, sigmas):
    return math.sqrt(Z90 * math.sqrt(B + sum(s ** 2 for s in sigmas)) / S)


def hist(x, w, edges=FIT_EDGES):
    ok = np.isfinite(x) & np.isfinite(w)
    h = np.histogram(x[ok], bins=edges, weights=w[ok])[0]
    h2 = np.histogram(x[ok], bins=edges, weights=w[ok] ** 2)[0]
    return h, h2


def _load_sens_tables(paths, pred_dirs):
    pl = _pl()
    frames, labels = [], set()
    for p in paths:
        t = pl.read_parquet(p)
        sample = _sample_of(p, t)
        t, lab = attach_preds(t, sample, pred_dirs)
        labels.update(lab)
        frames.append(t)
    return pl.concat(frames, how="diagonal"), sorted(labels)


def sensitivity_inputs(table, est_fn, universe="all"):
    """Per variant: background components and signal histograms (normalised to Table 19 with the
    NOMINAL scale factors, so shifted spectra keep their normalisation change)."""
    pl = _pl()
    if universe == "matched":
        ids = None
        for v in VARIANTS:
            m = set(_variant(table, v).filter(pl.col("match_id") >= 0)["match_id"].to_list())
            ids = m if ids is None else ids & m
        table = table.filter(pl.col("match_id").is_in(list(ids)))
    out = {}
    scale = {}
    for v in VARIANTS:
        tv = _variant(table, v).filter(pl.col("passAnaFull") > 0.5)
        sid = _np(tv, "sampleID").astype(int)
        w = _cvw(tv)
        e = est_fn(tv)
        comps = {}
        for code, comp in SAMPLE_COMPONENT.items():
            m = sid == code
            comps[comp] = (e[m], w[m])
        m0 = sid == 0
        sigw = _np(tv, "fluxWgt") * knumm(_np(tv, "trueE"), _np(tv, TARGET))
        if "isNuoneSig" in tv.columns:
            sigw = sigw * (_np(tv, "isNuoneSig") > 0.5)
        comps["sig"] = (e[m0], np.where(np.isfinite(sigw[m0]), sigw[m0], 0.0))
        if v == "nominal":
            for comp, (x, ww) in comps.items():
                ok = np.isfinite(x)
                tot = ww[ok].sum()
                scale[comp] = TN_NORM[comp] / tot if tot > 0 else np.nan
        out[v] = {}
        for comp, (x, ww) in comps.items():
            s = scale.get(comp, np.nan)
            if not np.isfinite(s):
                out[v][comp] = (np.zeros(len(FIT_EDGES) - 1), np.zeros(len(FIT_EDGES) - 1))
                continue
            h, h2 = hist(x, ww * s)
            out[v][comp] = (h, h2)
    missing = [c for c, s in scale.items() if not np.isfinite(s)]
    return out, scale, missing


def scenario_table(h, sigma_flux, sigma_det, tilt=0.0):
    """mu90 for counting and binned scenarios from histograms h[variant][component]."""
    B = sum(h["nominal"][c][0] for c in ("sm", "oth", "mec"))
    B2 = sum(h["nominal"][c][1] for c in ("sm", "oth", "mec"))
    S = h["nominal"]["sig"][0]
    d = {s: sum(h[s][c][0] for c in ("sm", "oth", "mec")) - B for s in SHIFTS}
    btot, stot = B.sum(), S.sum()
    calib_count2 = 0.5 * (d["calibup"].sum() ** 2 + d["calibdown"].sum() ** 2)
    f = B / btot if btot > 0 else B
    vcal = 0.5 * (np.outer(d["calibup"], d["calibup"]) + np.outer(d["calibdown"], d["calibdown"]))
    v_stat = np.diag(B + B2)
    v_norm = lambda s2: s2 * np.outer(f, f)  # noqa: E731
    ctr = np.array([0.5 * (lo + min(hi, 5.0)) for lo, hi in zip(FIT_EDGES[:-1], FIT_EDGES[1:])])
    span = np.ptp(ctr[B > 0]) if (B > 0).sum() > 1 else 1.0
    tv = B * tilt * 2.0 * (ctr - np.average(ctr, weights=np.maximum(B, 1e-12))) / span
    res = {
        "B": btot, "S": stot,
        "calib_count_up": float(d["calibup"].sum()), "calib_count_down": float(d["calibdown"].sum()),
        "counting_technote": counting_mu90(stot, btot, [sigma_flux, sigma_det]),
        "counting_stat": counting_mu90(stot, btot, []),
        "counting_flux_calib": counting_mu90(stot, btot, [sigma_flux, math.sqrt(calib_count2)]),
        "binned_stat": mu90(S, v_stat),
        "binned_norm": mu90(S, v_stat + v_norm(sigma_flux ** 2 + sigma_det ** 2)),
        "binned_flux_calib": mu90(S, v_stat + v_norm(sigma_flux ** 2) + vcal),
        "binned_flux_calib_detnorm": mu90(S, v_stat + v_norm(sigma_flux ** 2 + max(sigma_det ** 2 - calib_count2, 0.0)) + vcal),
        "binned_flux_calib_shape5": mu90(S, v_stat + v_norm(sigma_flux ** 2) + vcal + np.diag((0.05 * B) ** 2)),
    }
    if tilt:
        res["binned_flux_calib_tilt"] = mu90(S, v_stat + v_norm(sigma_flux ** 2) + vcal + np.outer(tv, tv))
    res["bins"] = {"edges": FIT_EDGES.tolist(), "B": B.tolist(), "S": S.tolist(),
                   "dB_calibup": d["calibup"].tolist(), "dB_calibdown": d["calibdown"].tolist()}
    return res


SCENARIO_TEXT = {
    "counting_technote": "counting, tech-note systematics (closure: 1.29)",
    "counting_stat": "counting, statistics only",
    "counting_flux_calib": "counting, flux + measured calib (no other det)",
    "binned_stat": "binned, statistics only",
    "binned_norm": "binned, tech-note systematics as normalisation",
    "binned_flux_calib": "binned, flux norm + measured calib template",
    "binned_flux_calib_detnorm": "binned, + rest of det term as normalisation",
    "binned_flux_calib_shape5": "binned, flux norm + calib + 5 % uncorrelated per bin",
    "binned_flux_calib_tilt": "binned, flux norm + calib + flux tilt",
}


def cmd_sensitivity(a):
    os.makedirs(a.out, exist_ok=True)
    table, labels = _load_sens_tables(a.tables, a.pred_dir)
    nomv = _variant(table, "nominal")
    good = ((nomv["passAnaFull"] > 0.5) & (nomv[TARGET] > 0)).to_numpy()
    k = calibration_factor(_np(nomv, TARGET), _np(nomv, "shwCalE"), good)
    estimators = {"shwCalE": lambda d: _np(d, "shwCalE"),
                  "shwCalE_calib": lambda d, k=k: _np(d, "shwCalE") / k,
                  "nueRecoLepE": lambda d: _np(d, "nueRecoLepE")}
    for l in labels:
        estimators[f"pred_{l}"] = (lambda d, c=f"pred_{l}": _np(d, c) if c in d.columns else np.full(d.height, np.nan))
    results = {"shwCalE_calibration_k": k, "sigma_flux": a.sigma_flux, "sigma_det": a.sigma_det,
               "universe": a.universe, "estimators": {}}
    for name, fn in estimators.items():
        h, scale, missing = sensitivity_inputs(table, fn, a.universe)
        if missing:
            print(f"{name}: no events for components {missing}; skipped")
            results["estimators"][name] = {"skipped": f"missing components {missing}"}
            continue
        results["estimators"][name] = scenario_table(h, a.sigma_flux, a.sigma_det, a.flux_tilt)
        results["estimators"][name]["scale_factors"] = scale

    # resolution scan: E_k = T + k (E_ref - T) for events with a true electron
    ref = a.scan_ref or (f"pred_{labels[0]}" if labels else "shwCalE_calib")
    scan_rows = []
    if ref in estimators:
        ref_fn = estimators[ref]
        ref_res = results["estimators"].get(ref, {})
        for kk in (1.0, 0.75, 0.5, 0.25, 0.0):
            def fn(d, kk=kk):
                t = _np(d, TARGET)
                e = ref_fn(d)
                return np.where(t > 0, t + kk * (e - t), e)
            h, _, missing = sensitivity_inputs(table, fn, a.universe)
            if missing:
                break
            # keep the reference estimator's calibration template, so only resolution changes
            r = scenario_table(h, a.sigma_flux, a.sigma_det, a.flux_tilt)
            if "bins" in ref_res:
                dB = {s: np.array(ref_res["bins"][f"dB_{s}"]) for s in SHIFTS}
                B = np.array(r["bins"]["B"])
                S = np.array(r["bins"]["S"])
                f = B / B.sum()
                vcal = 0.5 * sum(np.outer(dB[s], dB[s]) for s in SHIFTS)
                r["binned_flux_calib_refTemplate"] = mu90(S, np.diag(B) + a.sigma_flux ** 2 * np.outer(f, f) + vcal)
            scan_rows.append({"k": kk, **{key: r[key] for key in r if key.startswith(("binned", "counting"))}})
    results["resolution_scan"] = {"reference": ref, "rows": scan_rows}
    write_json(os.path.join(a.out, "sensitivity.json"), results)
    if scan_rows:
        keys = list(scan_rows[0])
        with open(os.path.join(a.out, "sensitivity_scan.csv"), "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for r in scan_rows:
                f.write(",".join(f"{r[key]:.5g}" for key in keys) + "\n")
    _sensitivity_md(a.out, results)


def _sensitivity_md(out, res):
    ests = [e for e, r in res["estimators"].items() if "skipped" not in r]
    if not ests:
        msg = ("No estimator had events in every component (sm, oth, mec, sig) after passAnaFull. "
               "Use the full samples (and --universe all if the matched universe is too small).")
        with open(os.path.join(out, "sensitivity.md"), "w", encoding="utf-8") as f:
            f.write(msg + "\n")
        print(msg)
        return
    scen = [s for s in SCENARIO_TEXT if any(s in res["estimators"][e] for e in ests)]
    lines = ["# Expected 90 % CL sensitivity, mu_nu [1e-9 muB] (Asimov)", "",
             f"Normalisation: tech note Table 19 (B = 836.6, S = 68.1 at 1.38e21 POT). "
             f"sigma_flux = {res['sigma_flux']}, sigma_det = {res['sigma_det']} (tech note eq. 28). "
             f"Universe: {res['universe']}. shwCalE calibration k = {res['shwCalE_calibration_k']:.4f}.", "",
             "| scenario | " + " | ".join(ests) + " |", "|---|" + "---:|" * len(ests)]
    for s in scen:
        lines.append(f"| {SCENARIO_TEXT[s]} | " + " | ".join(
            f"{res['estimators'][e].get(s, float('nan')):.3f}" for e in ests) + " |")
    lines.append("| calib count shift up / down [events] | " + " | ".join(
        f"{res['estimators'][e]['calib_count_up']:+.1f} / {res['estimators'][e]['calib_count_down']:+.1f}" for e in ests) + " |")
    scan = res["resolution_scan"]["rows"]
    if scan:
        lines += ["", f"Resolution scan (reference {res['resolution_scan']['reference']}; k = 0 is perfect resolution):", "",
                  "| k | binned_norm | binned_flux_calib | binned_flux_calib_refTemplate |", "|---:|---:|---:|---:|"]
        for r in scan:
            lines.append(f"| {r['k']:.2f} | {r['binned_norm']:.3f} | {r['binned_flux_calib']:.3f} | "
                         f"{r.get('binned_flux_calib_refTemplate', float('nan')):.3f} |")
    if "shwCalE_calib" in ests:
        e = res["estimators"]["shwCalE_calib"]
        ratio = e["binned_flux_calib"] / e["counting_technote"]
        lines += ["", f"Shape fit / counting (shwCalE_calib, flux norm + measured calib): {ratio:.3f} "
                      f"({100 * (1 - ratio):.0f} % better limit)."]
    path = os.path.join(out, "sensitivity.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", path)


# ------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("testkeys")
    s.add_argument("model_dirs", nargs="+")
    s.add_argument("--out", required=True)

    s = sub.add_parser("build")
    s.add_argument("--sample", required=True, help="nuone / nuecc / ndbg (used in file names)")
    for v in VARIANTS:
        s.add_argument(f"--{v}", nargs="+", required=True, help="CSV glob(s), quote them")
    s.add_argument("--testkeys", help="testkeys.parquet: restrict nominal to the models' test split")
    s.add_argument("--subruns", help="'run subrun' list applied to nominal (nd_bg batch 2)")
    s.add_argument("--keep", choices=["presel_any", "all"], default="presel_any")
    s.add_argument("--csv", action="store_true", help="also write eval_<sample>_<variant>.csv for infer")
    s.add_argument("--max-files", type=int, default=0, help="pilot: first N files per variant")
    s.add_argument("--overwrite", action="store_true",
                   help="with --csv: replace existing eval_<sample>_<variant>.csv files")
    s.add_argument("--out", required=True)

    s = sub.add_parser("infer")
    s.add_argument("model_dir")
    s.add_argument("csv")
    s.add_argument("--out", required=True)
    s.add_argument("--scale", type=float, default=1.0)
    s.add_argument("--scale-set", choices=sorted(SCALE_SETS), default="calo")
    s.add_argument("--device", default=None)
    s.add_argument("--num-workers", type=int, default=4)

    s = sub.add_parser("closure")
    s.add_argument("model_dir")
    s.add_argument("pred")
    s.add_argument("--out", required=True)

    s = sub.add_parser("response")
    s.add_argument("--table", required=True)
    s.add_argument("--pred-dir", nargs="*", default=[])
    s.add_argument("--out", required=True)

    s = sub.add_parser("cutflow")
    s.add_argument("--table", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("sensitivity")
    s.add_argument("--tables", nargs="+", required=True)
    s.add_argument("--pred-dir", nargs="*", default=[])
    s.add_argument("--universe", choices=["all", "matched"], default="all",
                   help="all: every row of the common run/subruns; matched: slices with all three twins")
    s.add_argument("--sigma-flux", type=float, default=TN_SIGMA_A,
                   help="normalisation systematic kept in every scenario (default 31.05)")
    s.add_argument("--sigma-det", type=float, default=TN_SIGMA_B,
                   help="detector term replaced by the measured calib template (default 77.58)")
    s.add_argument("--flux-tilt", type=float, default=0.10, help="linear flux tilt, fraction over 0.3-5 GeV")
    s.add_argument("--scan-ref", default=None, help="estimator for the resolution scan")
    s.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    {"testkeys": cmd_testkeys, "build": cmd_build, "infer": cmd_infer, "closure": cmd_closure,
     "response": cmd_response, "cutflow": cmd_cutflow, "sensitivity": cmd_sensitivity}[a.cmd](a)


if __name__ == "__main__":
    main()

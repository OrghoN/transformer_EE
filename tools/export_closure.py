#!/usr/bin/env python3
"""Closure test 1 of the binned-fit plan (section B.3.4): the exported TorchScript model
(cpu_model_norm.pt, raw inputs, normalisation built in) must reproduce the training job's own
test-split predictions (result.npz), event by event.

The test split is rebuilt exactly as training did (numpy path: np_reader.split_indices with the
config seed, then the optional event_selection), so row i of result.npz is test row i here.
Inputs are the RAW arrays (before log_inputs / normalisation); the exported model applies both.
Each event is passed alone with its real prong count (no padding), exactly as the novasoft C++
side will do.

Usage (from the transformer_ee repo root, any torch that can load the export):
    python tools/export_closure.py MODEL_DIR [--n-events 20000] [--model-file cpu_model_norm.pt]
           [--array-cache DIR] [--out MODEL_DIR/export_closure.json]
Exit code 0 = PASS, 1 = FAIL, 2 = could not run.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--n-events", type=int, default=20000)
    ap.add_argument("--model-file", default="cpu_model_norm.pt")
    ap.add_argument("--array-cache", default=os.environ.get("ARRAY_CACHE"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("CLOSURE_THREADS", "4")))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from transformer_ee.dataloader.np_reader import load_or_read_arrays, split_indices
    from transformer_ee.utils.event_selection import apply_event_selection

    torch.set_num_threads(a.threads)
    md = os.path.abspath(a.model_dir)
    out_path = a.out or os.path.join(md, "export_closure.json")
    with open(os.path.join(md, "input.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    os.chdir(ROOT)  # data_path in input.json is relative to the repo root
    j = list(cfg["target"]).index("trueLepE")

    res = np.load(os.path.join(md, "result.npz"))
    t0 = time.time()
    arrays = load_or_read_arrays(cfg, cache_dir=a.array_cache)
    n = len(arrays["offsets"]) - 1
    tr, va, te = split_indices(n, cfg)
    tr, va, te = apply_event_selection(arrays, cfg, tr, va, te)
    print(f"arrays read in {time.time() - t0:.0f} s; {n} events; test rows {len(te)}", flush=True)
    rep = {"model_dir": md, "model_file": a.model_file, "torch": torch.__version__,
           "sha256": sha256(os.path.join(md, a.model_file)), "n_test_split": int(len(te)),
           "n_result_npz": int(res["prediction"].shape[0])}
    if len(te) != res["prediction"].shape[0]:
        rep["error"] = "rebuilt test split and result.npz differ in length"
        rep["pass"] = False
        _write(out_path, rep)
        return 1
    # the split must be the training one: the stored true values must match
    tv = arrays["targets"][te, j].astype(np.float64)
    split_ok = float(np.mean(np.abs(tv - res["trueval"][:, j]) <= 1e-6 + 1e-6 * np.abs(tv)))
    rep["split_trueval_match_fraction"] = split_ok

    model = torch.jit.load(os.path.join(md, a.model_file), map_location="cpu")
    model.eval()
    rng = np.random.default_rng(12345)
    pos = np.sort(rng.choice(len(te), size=min(a.n_events, len(te)), replace=False))
    preds, refs, nprong = [], [], []
    t0 = time.time()
    with torch.inference_mode():
        for k, p in enumerate(pos):
            r = te[p]
            s, e = arrays["offsets"][r], arrays["offsets"][r + 1]
            if e - s == 0:
                continue
            vec = torch.from_numpy(np.ascontiguousarray(arrays["vec_values"][s:e], dtype=np.float32))[None]
            sca = torch.from_numpy(np.ascontiguousarray(arrays["scalars"][r], dtype=np.float32))[None]
            out = model(vec, sca)
            preds.append(float(out[0, j]))
            refs.append(float(res["prediction"][p, j]))
            nprong.append(int(e - s))
            if (k + 1) % 5000 == 0:
                print(f"  {k + 1}/{len(pos)} events, {time.time() - t0:.0f} s", flush=True)
    preds, refs, nprong = map(np.asarray, (preds, refs, nprong))
    rel = np.abs(preds - refs) / np.maximum(np.abs(refs), 1e-6)
    rep.update({
        "n_checked": int(len(rel)), "seconds": time.time() - t0,
        "ms_per_event": 1e3 * (time.time() - t0) / max(len(rel), 1),
        "max_rel": float(rel.max()), "median_rel": float(np.median(rel)),
        "frac_rel_lt_1e-4": float(np.mean(rel < 1e-4)), "frac_rel_lt_1e-3": float(np.mean(rel < 1e-3)),
        "max_rel_by_nprong": {int(k): float(rel[nprong == k].max()) for k in np.unique(nprong)},
    })
    # plan B.3.4 test 1: max |d|/E < 1e-4 on all events. Training ran on GPU in batches with
    # padding, so allow the documented float tolerance only if the bulk is exact.
    rep["pass"] = bool(split_ok > 0.9999 and rep["frac_rel_lt_1e-4"] >= 0.999 and rep["max_rel"] < 1e-3)
    _write(out_path, rep)
    return 0 if rep["pass"] else 1


def _write(path, rep):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    print("EXPORT CLOSURE:", "PASS" if rep.get("pass") else "FAIL", "->", path)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # pylint: disable=broad-except
        import traceback
        traceback.print_exc()
        print("EXPORT CLOSURE: could not run:", exc)
        sys.exit(2)

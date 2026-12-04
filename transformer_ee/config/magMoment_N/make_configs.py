"""
Generate the run configs of the second low-energy round, N0-N4
(docs/2026-12-03_queue_status_and_next_training_round.md §4), from the ND FHC baseline config.

    python transformer_ee/config/magMoment_N/make_configs.py               # N4 = N1 with seed 1
    python transformer_ee/config/magMoment_N/make_configs.py --n4-from N3  # once N1-N3 are in

N-base (common to all): trueLepE only (masked MAPE, coefficient 1), coherent calorimetric
noise sigma = 0.05, AdamW lr 1e-4 with 1 warm-up epoch and cosine decay to 1e-6, weight EMA
0.999, 12 epochs, early stopping off (the cosine schedule needs all epochs), best epoch on
lowE_passAnaFull_score smoothed over 2 epochs, resumable, split seed 0 and torch_seed 0
(weight init). Architecture unchanged.

    N0  full range                    N-base (reference)
    N1  range cut                     shwCalE < 2.0 GeV for train/valid/test, events without a
                                      true electron dropped from training, target-spectrum
                                      weights on 0-2 GeV
    N2  range cut, noise off          N1 without "noise"
    N3  range cut, log-L1             N1 + log output, L1 on log E
    N4  best of N1-N3, torch_seed 1   default N1; regenerate with --n4-from once N1-N3 are done.
                                      Same split ("seed" 0) as the others, only the weight init
                                      and batch order differ: the run-to-run spread. A gain
                                      between variants counts only if it is larger than this.

Each config has a "variant" key, so each run gets its own model_<hash> directory under
save/model/NOvA/magMomentAna/nd_fhc_N/. Re-running overwrites the N*.json files here (only
those). Changing a config changes its hash, i.e. its directory: a half-finished run is then
NOT resumed. Do not regenerate while a run of the queue is still to be resumed, except for N4
before it has started.
"""

import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "input_nova_magMomentAna.json")
SAVE_PATH = "save/model/NOvA/magMomentAna/nd_fhc_N"

# Reco cut defining the model's domain. shwCalE reads ~+10 % high with 5-7 % resolution, so
# true 1.5 GeV ~ 1.65 GeV in shwCalE; 2.0 GeV leaves > 4 sigma margin above the scored range.
RANGE_CUT_GEV = 2.0


def n_base(base):
    cfg = copy.deepcopy(base)
    cfg["target"] = ["trueLepE"]
    cfg["loss"] = {"kwargs": {"coefficients": [1.0],
                              "base_loss_names": ["masked mean absolute percentage error"]}}
    noise = copy.deepcopy(base["noise"])
    noise["std"] = 0.05
    noise["mode"] = "coherent"
    cfg["noise"] = noise
    cfg["optimizer"] = {"name": "AdamW", "kwargs": {"lr": 1e-4}}
    cfg["lr_schedule"] = {"name": "cosine", "warmup_epochs": 1, "min_lr": 1e-6}
    cfg["ema"] = {"decay": 0.999}
    cfg["model"]["epochs"] = 12
    cfg["early_stopping"] = {"enabled": False}
    cfg["model_selection"] = {"metric": "lowE_passAnaFull_score", "smooth_epochs": 2}
    cfg["resume"] = True
    cfg["seed"] = 0          # train/valid/test split (same for all N runs)
    cfg["torch_seed"] = 0    # weight init, shuffling, noise
    # calibrated shwCalE in the energy-dependence figures (also the trainer default; explicit here)
    cfg["reco_calibration"] = {"shwCalE": "auto"}
    return cfg


def range_cut(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["event_selection"] = {
        "all": {"shwCalE": [0.0, RANGE_CUT_GEV]},    # reco: applies to data identically
        "train": {"trueLepE": [0.0, 1e9]},           # truth, training only: drop no-electron events
    }
    # Flat per GeV in 0.1-1.5 GeV (0.05 GeV bins). 1.5-2.0 GeV gets density 0.3 instead of the
    # plan's 1.0: the shwCalE < 2 cut thins true 1.8-2.0 GeV (only low-fluctuating events pass),
    # and flattening those bins would up-weight that sculpted edge 3-4x. 0.3 is also R2's
    # setting, the only weight variant that helped in round 1.
    cfg["weight"] = {"name": "TargetSpectrumWeights",
                     "kwargs": {"edges_lin": [0.0, RANGE_CUT_GEV, 0.05], "edges_tail": [],
                                "focus_range": [0.1, 1.5], "tail_level": 0.3,
                                "alpha": 0.05, "max_weight": 20.0, "placeholder_weight": 1.0}}
    cfg["weight_per_target"] = True
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n4-from", default="N1", choices=["N1", "N2", "N3"],
                   help="variant whose config N4 repeats with torch_seed 1 (default N1)")
    a = p.parse_args()

    with open(BASE, encoding="utf-8") as f:
        base = json.load(f)

    nb = n_base(base)
    variants = {"N0_fullrange": nb, "N1_rangecut": range_cut(nb)}

    n2 = range_cut(nb)
    n2.pop("noise")
    variants["N2_rangecut_noNoise"] = n2

    n3 = range_cut(nb)
    n3["target_transform"] = {"trueLepE": "log"}
    n3["loss"] = {"kwargs": {"coefficients": [1.0], "base_loss_names": ["masked log absolute error"]}}
    variants["N3_rangecut_logL1"] = n3

    src = {"N1": "N1_rangecut", "N2": "N2_rangecut_noNoise", "N3": "N3_rangecut_logL1"}[a.n4_from]
    n4 = copy.deepcopy(variants[src])
    n4["torch_seed"] = 1
    n4["n4_from"] = src
    variants["N4_seed1"] = n4

    for name, cfg in variants.items():
        cfg["variant"] = name
        cfg["model_phys_name"] = f"{base['model_phys_name']}_{name}"
        cfg["save_path"] = SAVE_PATH
        path = os.path.join(HERE, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
            f.write("\n")
        print("wrote", os.path.relpath(path))


if __name__ == "__main__":
    main()

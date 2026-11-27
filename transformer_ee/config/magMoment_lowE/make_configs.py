"""
Generate the run configs of the low-energy study (docs/2026-11-26_plan_low_energy_optimisation.md
§3.9) from the ND FHC baseline config. Each variant changes ONE thing relative to R0, except the
combined runs R8-R10. Every config gets a "variant" key, so each run lands in its own
model_<hash> directory and can be identified from its input.json.

    python3 transformer_ee/config/magMoment_lowE/make_configs.py

Re-running overwrites the JSON files in this directory (and only those).
"""

import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "input_nova_magMomentAna.json")

with open(BASE, encoding="utf-8") as f:
    base = json.load(f)

LOG_L1 = {
    "target_transform": {"trueLepE": "log", "trueE": "log"},
    "loss": {"kwargs": {"coefficients": [0.5, 0.5],
                        "base_loss_names": ["masked log absolute error", "masked log absolute error"]}},
}

def spectrum_weights(tail_level):
    return {
        "weight": {"name": "TargetSpectrumWeights",
                   "kwargs": {"edges_lin": [0.0, 1.5, 0.05], "edges_tail": [2.0, 3.0, 5.0, 10.0],
                              "focus_range": [0.1, 1.5], "tail_level": tail_level,
                              "alpha": 0.05, "max_weight": 20.0, "placeholder_weight": 1.0}},
        "weight_per_target": True,
    }

def noise(std, mode="coherent"):
    n = copy.deepcopy(base["noise"])
    n["std"] = std
    n["mode"] = mode
    return {"noise": n}

LOG_INPUTS = {
    "log_inputs": {
        "names": ["png.calE",
                  "png.bpf[0].energy", "png.bpf[1].energy", "png.bpf[2].energy",
                  "png.bpf[0].overlapE", "png.bpf[1].overlapE", "png.bpf[2].overlapE",
                  "calE", "remPngCalE", "orphCalE", "shwCalE", "vtxE"],
        "eps": 0.001,
    }
}

MODEL_SELECTION = {"model_selection": {"metric": "lowE_passAnaFull_score", "smooth_epochs": 2}}

def merge(*parts):
    cfg = copy.deepcopy(base)
    for p in parts:
        for k, v in p.items():
            if k == "loss":
                cfg["loss"] = copy.deepcopy(v)
            else:
                cfg[k] = copy.deepcopy(v)
    return cfg

variants = {}

variants["R0_baseline"] = merge()
variants["R1_logL1"] = merge(LOG_L1)
variants["R2_weights_focus"] = merge(spectrum_weights(0.3))
variants["R3_weights_fine"] = merge(spectrum_weights(1.0))

r4 = merge()
r4["loss"]["kwargs"]["coefficients"] = [0.8, 0.2]
variants["R4_trueE_0p2"] = r4

r5 = merge()
r5["target"] = ["trueLepE"]
r5["loss"]["kwargs"] = {"coefficients": [1.0],
                        "base_loss_names": ["masked mean absolute percentage error"]}
variants["R5_single_target"] = r5

variants["R6_noise_0p05"] = merge(noise(0.05))

r7 = merge()
r7.pop("noise", None)          # no augmentation at all
variants["R7_noise_off"] = r7

# Combined default guess (revise after R1-R7): log-L1, focused weights on trueLepE only,
# trueE down-weighted, 5 % coherent noise, best epoch chosen on the low-E score.
r8 = merge(LOG_L1, spectrum_weights(0.3), noise(0.05), MODEL_SELECTION)
r8["loss"]["kwargs"]["coefficients"] = [0.8, 0.2]
variants["R8_combined"] = r8

r9 = copy.deepcopy(r8)
r9.update(copy.deepcopy(LOG_INPUTS))
variants["R9_combined_logInputs"] = r9

r10 = copy.deepcopy(r8)
r10["seed"] = 1
variants["R10_combined_seed1"] = r10

for name, cfg in variants.items():
    cfg["variant"] = name
    cfg["model_phys_name"] = f"{base['model_phys_name']}_{name}"
    cfg["save_path"] = "save/model/NOvA/magMomentAna/nd_fhc_lowE"
    path = os.path.join(HERE, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)
        f.write("\n")
    print("wrote", os.path.relpath(path))

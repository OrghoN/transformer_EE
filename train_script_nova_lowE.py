"""
Train one variant of the low-energy study (docs/2026-11-26_plan_low_energy_optimisation.md).

    python train_script_nova_lowE.py transformer_ee/config/magMoment_lowE/R1_logL1.json

Same as train_script_nova.py, but the config path is an argument instead of being hard-coded.
At the end it prints the model directory, which lowE_eval.py takes as input.
"""

import json
import sys

from transformer_ee.train import MVtrainer

if len(sys.argv) != 2:
    sys.exit(__doc__)

with open(sys.argv[1], encoding="UTF-8", mode="r") as f:
    input_d = json.load(f)

my_trainer = MVtrainer(input_d)
my_trainer.train_LCL()
my_trainer.eval()
print("MODEL_DIR", my_trainer.save_path)

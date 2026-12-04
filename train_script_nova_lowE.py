"""
Train one variant of the low-energy study (docs/2026-11-26_plan_low_energy_optimisation.md,
docs/2026-12-03_queue_status_and_next_training_round.md).

    python -u train_script_nova_lowE.py transformer_ee/config/magMoment_N/N1_rangecut.json

Same as train_script_nova.py, but the config path is an argument instead of being hard-coded.
At the end it prints the model directory, which lowE_eval.py takes as input.

With "resume": true in the config (all magMoment_N configs):
  - if the model directory already has result.csv, the run is complete: print MODEL_DIR and
    exit without loading any data (so a queue can simply be restarted after an interruption);
  - otherwise training continues after the last finished epoch (resume_state.pt), and
    resume_state.pt is deleted once the test evaluation has been written.
"""

import json
import os
import sys

from transformer_ee.utils import hash_dict

if len(sys.argv) != 2:
    sys.exit(__doc__)

with open(sys.argv[1], encoding="UTF-8", mode="r") as f:
    input_d = json.load(f)

save_path = os.path.join(input_d.get("save_path", "."), "model_" + hash_dict(input_d))
if input_d.get("resume", False) and os.path.exists(os.path.join(save_path, "result.csv")):
    print(f"{sys.argv[1]}: already complete (result.csv exists), nothing to do")
    print("MODEL_DIR", save_path)
    sys.exit(0)

from transformer_ee.train import MVtrainer  # noqa: E402  (after the cheap check)

my_trainer = MVtrainer(input_d)
my_trainer.train_LCL()
my_trainer.eval()
if input_d.get("resume", False):
    my_trainer.remove_resume_state()
print("MODEL_DIR", my_trainer.save_path)

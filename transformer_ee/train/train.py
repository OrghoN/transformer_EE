# ========================= train.py =========================

"""A module for training a model – revised with richer bookkeeping."""

import contextlib
import json
import os
import math
import random
from typing import Dict, List

import numpy as np
import torch
import pandas as pd

from transformer_ee.dataloader.load import get_train_valid_test_dataloader
from transformer_ee.logger.train_logger import BaseLogger
from transformer_ee.model import create_model
from transformer_ee.utils import get_gpu, hash_dict
from transformer_ee.utils.target_transform import (
    check_loss_consistency,
    log_target_columns,
    to_physical,
)

from .loss import (
    linear_combination_loss,
    abs_invariant_mass_squared_prediction_loss,
    loss_function,  # expose base losses for per‑component tracking
    weight_column,
)
from .loss_track import plot_loss
from .lr_schedule import lr_at, parse_lr_schedule
from .energy_plots import (
    CALIB_SUFFIX,
    DEFAULT_RECO_CALIBRATION,
    DEFAULT_RECO_ESTIMATORS,
    FOCUS_Y_CLIP_PCT,
    calibrated_label,
    calibration_factor,
    LOW_E_SCORE_BIN_GEV,
    LOW_E_SCORE_RANGE,
    focus_bin_edges,
    full_range_bin_edges,
    low_energy_bin_edges,
    low_energy_score,
    plot_energy_dependence,
)
from .optimizer import create_optimizer

# -----------------------------------------------------------------------------
# Alpha / Beta schedules (unchanged)
# -----------------------------------------------------------------------------

def alpha(epoch: float, a_start: float = 1.0, a_end: float = 1.0, k: float = 1.0, x0: float = 6.0) -> float:
    """Decreasing S‑curve from a_start→a_end over ~10 epochs by default."""
    return a_end + (a_start - a_end) / (1 + math.exp(k * (epoch - x0)))


def beta(epoch: float, b_start: float = 0.01, b_end: float = 1.0, k: float = 1.0, x0: float = 6.0) -> float:
    """Increasing S‑curve from b_start→b_end over ~10 epochs by default."""
    return b_start + (b_end - b_start) / (1 + math.exp(-k * (epoch - x0)))

# -----------------------------------------------------------------------------
# Memory monitoring
# -----------------------------------------------------------------------------

def _memory_in_use_gib() -> float | None:
    """
    Memory used by this process and all its descendants (DataLoader workers), in GiB, as the
    sum of PSS from /proc/<pid>/smaps_rollup: pages shared copy-on-write between the trainer
    and its forked workers are counted once, as a memory limit counts them.
    Returns None where /proc does not provide this (non-Linux).
    """
    try:
        children: Dict[int, List[int]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", encoding="ascii") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(entry))
        todo, total_kib = [os.getpid()], 0
        while todo:
            pid = todo.pop()
            todo.extend(children.get(pid, []))
            try:
                with open(f"/proc/{pid}/smaps_rollup", encoding="ascii") as f:
                    for line in f:
                        if line.startswith("Pss:"):
                            total_kib += int(line.split()[1])
                            break
            except OSError:
                continue
        return total_kib / 2**20
    except OSError:
        return None


# -----------------------------------------------------------------------------
# Trainer class
# -----------------------------------------------------------------------------

class MVtrainer:
    r"""
    Multivariate trainer with detailed loss breakdown.
    """

    # ------------------------------------------------------------------
    # construction & bookkeeping containers
    # ------------------------------------------------------------------

    def __init__(self, input_d: dict, logger: BaseLogger | None = None):
        # Optional "torch_seed": seeds torch/numpy/python RNGs (weight init, shuffling, noise)
        # before anything is built. "seed" only fixes the train/valid/test split, so two runs
        # that differ only in torch_seed are evaluated on the same events.
        if input_d.get("torch_seed") is not None:
            ts = int(input_d["torch_seed"])
            torch.manual_seed(ts)
            np.random.seed(ts)
            random.seed(ts)
            print("torch_seed:", ts)
        self.gpu_device = get_gpu()
        self.input_d = input_d
        self.logger = logger
        print(json.dumps(self.input_d, indent=4))
        # A single, ever-increasing step counter for W&B
        self.global_step = 0

        # dataloaders & model
        (
            self.trainloader,
            self.validloader,
            self.testloader,
            self.train_set_stat,
        ) = get_train_valid_test_dataloader(input_d)
        check_loss_consistency(self.input_d)
        self.net = create_model(self.input_d).to(self.gpu_device)
        self._init_log_output_bias()
        self.optimizer = create_optimizer(self.input_d, self.net)

        # Optional "lr_schedule" (see lr_schedule.py): the learning rate is set before every
        # optimizer step from the global batch index; without it the lr stays constant.
        self.lr_schedule = parse_lr_schedule(self.input_d.get("lr_schedule"))
        self.base_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
        self.current_lr = self.base_lrs[0] if self.base_lrs else float("nan")

        # Optional "ema": {"decay": 0.999}. An exponential moving average of the weights,
        # updated after every optimizer step. Validation, model selection and all saved
        # checkpoints (best_model.zip, last_model*.zip) then use the EMA weights; the training
        # loss is that of the raw weights. Removes most of the epoch-to-epoch wobble.
        self.ema = None
        ema_cfg = self.input_d.get("ema")
        if ema_cfg:
            from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn  # pylint: disable=C0415

            decay = float(ema_cfg.get("decay", 0.999))
            self.ema = AveragedModel(
                self.net, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True
            )
            print(f"EMA of the weights on, decay {decay}")

        # Optional "amp": "bf16" -> forward pass and loss of the TRAINING step under
        # torch.autocast(bfloat16) on CUDA (no GradScaler needed). Validation and test stay fp32.
        amp = self.input_d.get("amp")
        if amp not in (None, False, "bf16"):
            raise ValueError(f'amp must be "bf16" or absent, got {amp!r}')
        self.amp_bf16 = amp == "bf16" and self.gpu_device.type == "cuda"
        if amp == "bf16" and not self.amp_bf16:
            print("[WARN] amp bf16 requested but no CUDA device; training in fp32")
        elif self.amp_bf16:
            print("bf16 autocast on for the training step")

        # Optional "resume": true -> after every epoch the full training state is written to
        # resume_state.pt in the model directory, and a new start of the same config (same
        # directory, since the name is the config hash) continues after the last finished epoch.
        self.resume = bool(self.input_d.get("resume", False))
        # Tracks the best (minimum) validation loss observed so far.
        # For minimization objectives, +inf is the correct scale-independent sentinel.
        self.best_val_loss_sentinel = float("inf")
        # Optional "model_selection": {"metric": "lowE_passAnaFull_score", "smooth_epochs": 1}.
        # best_model.zip and early stopping then follow that training_history.csv column
        # (lower is better) instead of the total validation loss. train_LCL only.
        sel_cfg = self.input_d.get("model_selection") or {}
        self.selection_metric = sel_cfg.get("metric")
        self.selection_smooth = max(1, int(sel_cfg.get("smooth_epochs", 1)))
        self.best_model_selection_value: float | None = None
        self.best_model_epoch: int | None = None
        self.best_model_val_loss: float | None = None
        self.last_model_epoch: int | None = None
        self.last_model_val_loss: float | None = None
        self.print_interval = self.input_d.get("print_interval", 1)

        # Checkpoint retention policy.
        # keep_last_n_epoch_checkpoints controls optional rolling files
        # like last_model_epoch_0010.zip used for long runs and diagnostics.
        ckpt_cfg = self.input_d.get("checkpointing", {})
        default_keep_last_n = (
            int(self.input_d.get("early_stopping", {}).get("window", 5))
            if self.input_d.get("early_stopping", {}).get("enabled", False)
            else 0
        )
        self.keep_last_n_epoch_checkpoints = max(
            0, int(ckpt_cfg.get("keep_last_n_epoch_checkpoints", default_keep_last_n))
        )
        self._epoch_checkpoint_history: List[str] = []

        # Optional early stopping.
        # Stops when percent improvement in val loss over a recent window
        # drops below min_delta_pct.
        early_cfg = self.input_d.get("early_stopping", {})
        self.early_stopping_enabled = bool(early_cfg.get("enabled", False))
        configured_window = int(early_cfg.get("window", 5))
        if self.early_stopping_enabled and configured_window < 2:
            raise ValueError(
                "early_stopping.window must be >= 2 when early stopping is enabled. "
                f"Received {configured_window}."
            )
        self.early_stopping_window = (
            max(2, configured_window)
            if self.early_stopping_enabled
            else max(1, configured_window)
        )

        default_min_delta_pct = 0.1
        self.early_stopping_min_delta_pct = float(
            early_cfg.get("min_delta_pct", default_min_delta_pct)
        )
        if self.early_stopping_enabled and self.early_stopping_min_delta_pct <= 0.0:
            raise ValueError(
                "early_stopping.min_delta_pct must be > 0 when early stopping is enabled. "
                f"Received {self.early_stopping_min_delta_pct}."
            )
        self.early_stop_triggered = False
        self.early_stop_epoch: int | None = None

        # epoch‑wise aggregates (legacy)
        self.train_loss_list_per_epoch: List[float] = []
        self.valid_loss_list_per_epoch: List[float] = []

        # NEW – component‑wise LCL contributions (shape = [epochs, n_vars])
        self.train_comp_loss_per_epoch: List[torch.Tensor] = []
        self.valid_comp_loss_per_epoch: List[torch.Tensor] = []

        # NEW – specialised trackers for PredInvMass scheme
        self.alpha_list: List[float] = []
        self.beta_list: List[float] = []
        self.train_pred_mass_per_epoch: List[float] = []
        self.valid_pred_mass_per_epoch: List[float] = []
        self.train_alpha_LCL_per_epoch: List[float] = []
        self.train_beta_PM_per_epoch: List[float] = []
        self.valid_alpha_LCL_per_epoch: List[float] = []
        self.valid_beta_PM_per_epoch: List[float] = []

        # misc
        self.epochs = input_d["model"].get("epochs", 100)
        print("epochs: ", self.epochs)
        self.save_path = os.path.join(input_d.get("save_path", "."), "model_" + hash_dict(self.input_d))
        os.makedirs(self.save_path, exist_ok=True)
        self._dump_static_json()

    # ------------------------------------------------------------------
    # helper
    # ------------------------------------------------------------------

    def _dump_static_json(self):
        input_json = os.path.join(self.save_path, "input.json")
        if not os.path.exists(input_json):
            with open(input_json, "w") as f:
                json.dump(self.input_d, f, indent=4)

        stat_json = os.path.join(self.save_path, "trainset_stat.json")
        if not os.path.exists(stat_json):
            with open(stat_json, "w") as f:
                json.dump(self.train_set_stat, f, indent=4)

    # ------------------------------------------------------------------
    # core training loops – LCL only
    # ------------------------------------------------------------------

    def _init_log_output_bias(self):
        """For targets with "target_transform": "log", start the output bias at the training
        median of log(target) so the first epoch does not have to learn the overall scale.
        Only possible when the training dataset exposes its targets (numpy path); skipped
        otherwise."""
        cols = log_target_columns(self.input_d)
        if not cols:
            return
        ds = self.trainloader.dataset
        arrays, rows = getattr(ds, "arrays", None), getattr(ds, "rows", None)
        if not isinstance(arrays, dict) or "targets" not in arrays or rows is None:
            print("[INFO] log targets: training targets not accessible, output bias not initialised")
            return
        if getattr(self.net, "use_new_head", False):
            layer = self.net.new_head[-1]
        else:
            layer = getattr(self.net, "linear3", None)
        if layer is None or getattr(layer, "bias", None) is None:
            print("[INFO] log targets: no output bias found, not initialised")
            return
        tgt = arrays["targets"][rows]
        with torch.no_grad():
            for j in cols:
                t = tgt[:, j].astype(np.float64)
                t = t[np.isfinite(t) & (t > 0)]
                if t.size:
                    layer.bias[j] = float(np.median(np.log(t)))
                    print(f"[INFO] log target {self.input_d['target'][j]}: output bias set to "
                          f"median log E = {float(layer.bias[j]):+.3f}")

    # ------------------------------------------------------------------
    # lr schedule, EMA, mixed precision, resume
    # ------------------------------------------------------------------

    def _eval_net(self):
        """The weights that are validated and saved: the EMA copy if configured, else the net."""
        return self.ema.module if self.ema is not None else self.net

    def _autocast(self):
        if self.amp_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _set_lr(self, step: int, steps_per_epoch: int):
        if self.lr_schedule is None:
            return
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = lr_at(step, steps_per_epoch, self.epochs, base, self.lr_schedule)
        self.current_lr = self.optimizer.param_groups[0]["lr"]

    def _resume_path(self) -> str:
        return os.path.join(self.save_path, "resume_state.pt")

    def _save_resume_state(self, next_epoch: int, finished: bool):
        """Everything needed to continue after `next_epoch` finished epochs, written atomically
        (tmp file + rename) so that a kill during the write leaves the previous state intact.
        best_model.zip / last_model*.zip stay plain weight files."""
        cuda = torch.cuda.is_available()
        state = {
            "format": 1,
            "config_hash": hash_dict(self.input_d),
            "next_epoch": int(next_epoch),
            "finished": bool(finished),
            "model": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "global_step": int(self.global_step),
            "current_lr": float(self.current_lr),
            "train_loss": [float(x) for x in self.train_loss_list_per_epoch],
            "valid_loss": [float(x) for x in self.valid_loss_list_per_epoch],
            "train_comp": [x.detach().cpu().tolist() for x in self.train_comp_loss_per_epoch],
            "valid_comp": [x.detach().cpu().tolist() for x in self.valid_comp_loss_per_epoch],
            "epoch_history": getattr(self, "epoch_history", []),
            "energy_dependence_rows": getattr(self, "_energy_dependence_rows", []),
            "best": {
                "sentinel": self.best_val_loss_sentinel,
                "epoch": self.best_model_epoch,
                "val_loss": self.best_model_val_loss,
                "selection_value": self.best_model_selection_value,
            },
            "last": {"epoch": self.last_model_epoch, "val_loss": self.last_model_val_loss},
            "epoch_checkpoint_history": list(self._epoch_checkpoint_history),
            "early_stop": {"triggered": self.early_stop_triggered, "epoch": self.early_stop_epoch},
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if cuda else None,
            },
        }
        tmp = self._resume_path() + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self._resume_path())

    def _load_resume_state(self) -> int:
        """Restore resume_state.pt if present; return the first epoch to run (0 = fresh start,
        self.epochs = training already finished)."""
        path = self._resume_path()
        if not os.path.exists(path):
            print("resume: no resume_state.pt in", self.save_path, "-> starting from epoch 1")
            return 0
        # our own file; contains numpy/python RNG states, hence weights_only=False
        st = torch.load(path, map_location="cpu", weights_only=False)
        if st.get("config_hash") != hash_dict(self.input_d):
            raise RuntimeError(f"{path} was written by a different config; move it away to start fresh")
        self.net.load_state_dict(st["model"])
        self.optimizer.load_state_dict(st["optimizer"])
        if self.ema is not None:
            if st.get("ema") is None:
                raise RuntimeError(f"{path} has no EMA state but the config asks for one")
            self.ema.load_state_dict(st["ema"])
        self.global_step = int(st["global_step"])
        self.current_lr = float(st.get("current_lr", self.current_lr))
        dev = self.gpu_device
        self.train_loss_list_per_epoch = [torch.tensor(v) for v in st["train_loss"]]
        self.valid_loss_list_per_epoch = [torch.tensor(v) for v in st["valid_loss"]]
        self.train_comp_loss_per_epoch = [torch.tensor(v, device=dev) for v in st["train_comp"]]
        self.valid_comp_loss_per_epoch = [torch.tensor(v, device=dev) for v in st["valid_comp"]]
        self.epoch_history = list(st["epoch_history"])
        self._energy_dependence_rows = list(st["energy_dependence_rows"])
        b = st["best"]
        self.best_val_loss_sentinel = b["sentinel"]
        self.best_model_epoch = b["epoch"]
        self.best_model_val_loss = b["val_loss"]
        self.best_model_selection_value = b["selection_value"]
        self.last_model_epoch = st["last"]["epoch"]
        self.last_model_val_loss = st["last"]["val_loss"]
        self._epoch_checkpoint_history = list(st["epoch_checkpoint_history"])
        self.early_stop_triggered = st["early_stop"]["triggered"]
        self.early_stop_epoch = st["early_stop"]["epoch"]
        rng = st["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        nxt = int(st["next_epoch"])
        if st.get("finished"):
            print(f"resume: training already finished ({nxt} epochs) -> skipping to the test evaluation")
            return self.epochs
        print(f"resume: continuing after epoch {nxt} of {self.epochs} (state from {path})")
        return nxt

    def remove_resume_state(self):
        """Delete resume_state.pt (call after the test evaluation has been written)."""
        if os.path.exists(self._resume_path()):
            os.remove(self._resume_path())

    def _check_tensor(self, name: str, t: torch.Tensor, max_print: int = 3):
        """Debug helper: print NaN/Inf and basic stats for a tensor."""
        if t is None:
            print(f"[CHECK] {name}: is None")
            return

        if not isinstance(t, torch.Tensor):
            print(f"[CHECK] {name}: not a tensor (type={type(t)})")
            return

        has_nan = torch.isnan(t).any().item()
        has_inf = torch.isinf(t).any().item()
        print(
            f"[CHECK] {name}: shape={tuple(t.shape)}, "
            f"nan={has_nan}, inf={has_inf}, "
            f"min={t.min().item() if t.numel() > 0 else 'NA'}, "
            f"max={t.max().item() if t.numel() > 0 else 'NA'}"
        )
        if has_nan or has_inf:
            flat = t.flatten()
            idx = torch.nonzero(torch.isnan(flat) | torch.isinf(flat)).squeeze()
            idx = idx[:max_print] if idx.numel() > max_print else idx
            print(f"  -> first problematic indices in {name}: {idx.tolist()}")
            print(f"  -> values at those indices: {flat[idx].tolist()}")

    def train_LCL(self):
        """Standard LCL training with per‑component loss tracking."""
        # torch.autograd.set_detect_anomaly(True) #debugging-----
        
        loss_kwargs = self.input_d["loss"]["kwargs"]
        base_loss_names = loss_kwargs["base_loss_names"]
        coeffs = loss_kwargs["coefficients"]
        n_vars = len(base_loss_names)

        # Monitoring: loss.png, accuracy_<target>.png and energy_dependence_<target>.png are
        # redrawn once per epoch, after the end-of-epoch validation pass.

        steps_per_epoch = len(self.trainloader)
        start_epoch = self._load_resume_state() if self.resume else 0

        for epoch in range(start_epoch, self.epochs):
            # ------------------- training -------------------
            self.net.train()
            epoch_total_loss = []
            comp_sum = torch.zeros(n_vars, device=self.gpu_device)

            for batch_idx, batch in enumerate(self.trainloader):
                self._set_lr(epoch * steps_per_epoch + batch_idx, steps_per_epoch)
                vec, sca, msk, tgt, wgt = [x.to(self.gpu_device) for x in batch]

                # ---- ONE-TIME DEEP CHECK ON FIRST BATCH ----
                if epoch == 0 and batch_idx == 0:
                    print("\n=== DEBUG: First training batch sanity check ===")
                    self._check_tensor("vec", vec)
                    self._check_tensor("sca", sca)
                    self._check_tensor("msk", msk)
                    self._check_tensor("tgt", tgt)
                    self._check_tensor("wgt", wgt)
                    # inspect per-target column ranges
                    for j in range(tgt.shape[1]):
                        col = tgt[:, j]
                        self._check_tensor(f"tgt[:, {j}]", col)
                    print("=== END first batch sanity check ===\n")

                with self._autocast():
                    out = self.net.forward(vec, sca, msk)
                out = out.float()   # loss in fp32 (no-op without autocast)

                if epoch == 0 and batch_idx == 0:
                    print("\n=== DEBUG: First forward pass output ===")
                    self._check_tensor("out", out)
                    for j in range(out.shape[1]):
                        self._check_tensor(f"out[:, {j}]", out[:, j])
                    print("=== END forward output check ===\n")

                # total loss (legacy)
                lcl_loss = linear_combination_loss(out, tgt, weight=wgt, **loss_kwargs)
                if epoch == 0 and batch_idx == 0:
                    print(f"[DEBUG] lcl_loss on first batch: {lcl_loss}")

                # component‑wise contributions (un‑weighted by alpha/beta)
                for j, (name, coef) in enumerate(zip(base_loss_names, coeffs)):
                    comp_j = (
                        coef
                        * loss_function[name](out[:, j], tgt[:, j], weight_column(wgt, j))
                        .detach()
                    )
                    comp_sum[j] += comp_j

                # step
                self.optimizer.zero_grad()
                lcl_loss.backward()

                if epoch == 0 and batch_idx == 0:
                    print("\n=== DEBUG: Gradient check (first batch) ===")
                    bad_params = []
                    for name, p in self.net.named_parameters():
                        if p.grad is None:
                            continue
                        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                            bad_params.append(name)
                    if bad_params:
                        print("NaN/Inf gradients in parameters:", bad_params)
                    else:
                        print("No NaN/Inf gradients detected in first batch.")
                    print("=== END gradient check ===\n")
        
                self.optimizer.step()
                if self.ema is not None:
                    self.ema.update_parameters(self.net)

                epoch_total_loss.append(lcl_loss.detach())
                # ---- W&B per-step logging (main process only) ----
                if self.logger is not None:
                    # ensure plain Python floats; also log a monotonic step
                    self.logger.log({
                        "train/loss": float(lcl_loss.detach().item()),
                        "train/step": int(self.global_step),
                        "epoch": int(epoch),
                    }, step=int(self.global_step))
                self.global_step += 1


                if batch_idx % self.print_interval == 0:
                    print(f"Epoch: {epoch}, batch: {batch_idx} Loss: {lcl_loss:0.4f}")


            # epoch aggregates
            self.train_loss_list_per_epoch.append(torch.mean(torch.tensor(epoch_total_loss)))
            self.train_comp_loss_per_epoch.append(comp_sum / len(self.trainloader))

            # ------------------- validation -------------------
            val_loss, val_comp, val_out, val_tgt = self._validate_LCL(
                loss_kwargs, base_loss_names, coeffs, n_vars
            )
            self.valid_loss_list_per_epoch.append(val_loss)
            self.valid_comp_loss_per_epoch.append(val_comp)

            # end-of-epoch monitoring point (plots + CSVs)
            self._record_epoch(
                epoch + 1, epoch_total_loss, self.train_comp_loss_per_epoch[-1],
                val_loss, val_out, val_tgt,
            )

            # ---- Optional: epoch-level summaries (once per epoch) ----
            if self.logger is not None:
                tr = float(self.train_loss_list_per_epoch[-1].detach().cpu().item()
                           if hasattr(self.train_loss_list_per_epoch[-1], "detach") else
                           float(self.train_loss_list_per_epoch[-1]))
                va = float(self.valid_loss_list_per_epoch[-1].detach().cpu().item()
                           if hasattr(self.valid_loss_list_per_epoch[-1], "detach") else
                           float(self.valid_loss_list_per_epoch[-1]))
                # batch components (example: log as a small dict)
                comp = self.train_comp_loss_per_epoch[-1].detach().cpu().tolist()
                comp_dict = {f"train/comp_{j}": float(x) for j, x in enumerate(comp)}
                self.logger.log({
                    "epoch": int(epoch),
                    "train/loss_epoch": tr,
                    "valid/loss_epoch": va,
                    **comp_dict,
                    "train/step": int(self.global_step),  # keeps charts aligned
                }, step=int(self.global_step))

            # ------------------- bookkeeping & plots -------------------
            # loss.png is drawn by _record_epoch, not here.
            should_stop = self._checkpoint_and_plot(epoch, scheme="LCL", n_vars=n_vars, plot=False)
            if self.resume:
                self._save_resume_state(epoch + 1, finished=should_stop or epoch + 1 >= self.epochs)
            if should_stop:
                break

        self._finalize_checkpoint_layout()

        if self.logger:
            self.logger.close()

    # ------------------------------------------------------------------
    # per-epoch monitoring helpers (used by train_LCL)
    # ------------------------------------------------------------------

    def _validate_LCL(self, loss_kwargs, base_loss_names, coeffs, n_vars):
        """One pass over the validation set, with the EMA weights when "ema" is configured.

        Returns (mean LCL loss, per-component loss, predictions, targets); predictions and
        targets are CPU numpy arrays of shape (n_valid, n_targets) in physical units (the
        targets are not normalised by the dataset; log-transformed outputs are converted with
        to_physical).
        """
        net = self._eval_net()
        net.eval()
        val_losses = []
        comp_val_sum = torch.zeros(n_vars, device=self.gpu_device)
        outs, tgts = [], []
        with torch.no_grad():
            for batch in self.validloader:
                vec, sca, msk, tgt, wgt = [x.to(self.gpu_device) for x in batch]
                out = net.forward(vec, sca, msk)
                lcl_loss = linear_combination_loss(out, tgt, weight=wgt, **loss_kwargs)
                for j, (name, coef) in enumerate(zip(base_loss_names, coeffs)):
                    comp_val_sum[j] += (
                        coef * loss_function[name](out[:, j], tgt[:, j], weight_column(wgt, j)).detach()
                    )
                val_losses.append(lcl_loss.detach())
                # physical units (GeV): exp() on log-transformed targets
                outs.append(to_physical(out.detach(), self.input_d).cpu().numpy())
                tgts.append(tgt.detach().cpu().numpy())
        return (
            torch.mean(torch.tensor(val_losses)),
            comp_val_sum / len(self.validloader),
            np.concatenate(outs),
            np.concatenate(tgts),
        )

    @staticmethod
    def _accuracy_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
        """Accuracy of one target on the validation set, from r = (pred - true) / true.

        Only events with true > 0 are used, so the trueLepE = -0.5 placeholder of background
        events is excluded (same convention as the masked MAPE loss). Unweighted.
        """
        sel = true > 0
        if not np.any(sel):
            nan = float("nan")
            return {"mean": nan, "median": nan, "std": nan, "q68": nan, "n": 0}
        r = (pred[sel] - true[sel]) / true[sel]
        q16, q50, q84 = np.percentile(r, [16, 50, 84])
        return {
            "mean": float(np.mean(r)),
            "median": float(q50),
            "std": float(np.std(r)),
            "q68": float(0.5 * (q84 - q16)),
            "n": int(sel.sum()),
        }

    def _record_epoch(self, epoch_pos, train_losses, train_comp, val_loss, val_out, val_tgt):
        """Store one per-epoch point (epoch_pos = number of completed epochs) and redraw loss.png (linear y-axis),
        energy_dependence_<target>.png, accuracy_<target>.png and training_history.csv in
        save_path."""
        if not hasattr(self, "epoch_history"):
            self.epoch_history: List[Dict[str, float]] = []

        target_names = self.input_d["target"]
        row: Dict[str, float] = {
            "epoch": float(epoch_pos),
            "train_loss": float(torch.mean(torch.tensor(train_losses)).item()) if train_losses else float("nan"),
            "valid_loss": float(val_loss.item()),
            "lr": float(self.current_lr),   # learning rate of the last batch of the epoch
        }
        for j, name in enumerate(target_names):
            row[f"train_loss_{name}"] = float(train_comp[j].item())
        for j, name in enumerate(target_names):
            for k, v in self._accuracy_metrics(val_out[:, j], val_tgt[:, j]).items():
                row[f"{name}_{k}"] = v
        row.update(self._low_energy_metrics(val_out, val_tgt))
        self.epoch_history.append(row)

        hist = self.epoch_history
        x = [h["epoch"] for h in hist]

        # loss.png, one point per epoch
        metrics: Dict[str, List] = {
            "Training Loss Total": [h["train_loss"] for h in hist],
            "Validation Loss Total": [h["valid_loss"] for h in hist],
        }
        for j, name in enumerate(target_names):
            metrics[f"Train: Var. {j} ({name})"] = [h[f"train_loss_{name}"] for h in hist]
        plot_loss(metrics, self.save_path, x=x, logy=False)

        # energy_dependence_<target>.png and _lowE.png: median % error vs true energy,
        # model vs standard reco (overwritten every epoch)
        self._plot_energy_dependence(epoch_pos, val_out, val_tgt)

        # accuracy_<target>.png, one per target
        for name in target_names:
            acc = {
                "Bias: mean of (pred-true)/true": [h[f"{name}_mean"] for h in hist],
                "Bias: median of (pred-true)/true": [h[f"{name}_median"] for h in hist],
                "Resolution: RMS of (pred-true)/true": [h[f"{name}_std"] for h in hist],
                "Resolution: 68% half-width of (pred-true)/true": [h[f"{name}_q68"] for h in hist],
            }
            safe = name.replace("/", "_").replace(" ", "_")
            plot_loss(
                acc, self.save_path, x=x, filename=f"accuracy_{safe}.png", logy=False,
                ylabel="(pred - true) / true", title=f"Validation accuracy: {name}", zero_line=True,
            )

        pd.DataFrame(hist).to_csv(os.path.join(self.save_path, "training_history.csv"), index=False)

        summary = ", ".join(
            f"{name}: bias {row[f'{name}_median']:+.4f}, res68 {row[f'{name}_q68']:.4f}"
            for name in target_names
        )
        for key in ("lowE_passAnaFull_score", "lowE_all_score"):
            if key in row:
                summary += f", {key} {row[key]:.3f}"
                break
        mem = _memory_in_use_gib()
        mem_txt = f" | host memory {mem:.2f} GiB" if mem is not None else ""
        print(
            f"[epoch {epoch_pos:.0f} done] train_loss: {row['train_loss']:0.4f}, "
            f"valid_loss: {row['valid_loss']:0.4f} | {summary}{mem_txt}"
        )

    def _low_energy_metrics(self, val_out, val_tgt) -> Dict[str, float]:
        """Low-energy figure of merit of one target (default trueLepE) on the validation set:
        per 0.1 GeV bin in 0.3-1.5 GeV, IQR/2 and |median| of the percent error, averaged over
        bins (see energy_plots.low_energy_score). Columns lowE_<selection>_{res_iqr,abs_bias,
        score} for the selections all, passAnaFull and passAnaFull_nuoneSig (when the eval
        columns exist). On the first call, the same numbers for the standard reco estimators
        are written to reco_reference.json (they do not change between epochs).

        Config (optional): "lowE_metric": {"target": "trueLepE", "range": [0.3, 1.5],
        "bin_width": 0.1, "bias_weight": 1.0}.
        """
        names = list(self.input_d["target"])
        cfg = self.input_d.get("lowE_metric", {})
        tname = cfg.get("target", "trueLepE" if "trueLepE" in names else names[0])
        if tname not in names:
            return {}
        j = names.index(tname)
        lo, hi = cfg.get("range", LOW_E_SCORE_RANGE)
        kw = {
            "lo": float(lo), "hi": float(hi),
            "width": float(cfg.get("bin_width", LOW_E_SCORE_BIN_GEV)),
            "bias_weight": float(cfg.get("bias_weight", 1.0)),
        }

        extra = self._valid_eval_columns()
        n_valid = len(val_tgt)
        selections = {"all": np.ones(n_valid, dtype=bool)}
        if "passAnaFull" in extra and len(extra["passAnaFull"]) == n_valid:
            selections["passAnaFull"] = extra["passAnaFull"] > 0.5
            if "isNuoneSig" in extra and len(extra["isNuoneSig"]) == n_valid:
                selections["passAnaFull_nuoneSig"] = selections["passAnaFull"] & (extra["isNuoneSig"] > 0.5)

        true = val_tgt[:, j].astype(np.float64)
        row: Dict[str, float] = {}
        for sel_name, mask in selections.items():
            sc = low_energy_score(true, val_out[:, j].astype(np.float64), mask, **kw)
            for k in ("res_iqr", "abs_bias", "score"):
                row[f"lowE_{sel_name}_{k}"] = sc[k]

        if not getattr(self, "_reco_reference_written", False):
            reco_cfg = self.input_d.get("reco_comparison", DEFAULT_RECO_ESTIMATORS)
            calib = self._reco_calibration(val_tgt)
            ref = {"target": tname, **kw, "estimators": {},
                   "calibration": {col: k for (t, col), k in calib.items() if t == tname}}
            for col in reco_cfg.get(tname, []):
                if col in extra and len(extra[col]) == n_valid:
                    ref["estimators"][col] = {
                        s: low_energy_score(true, extra[col], m, **kw) for s, m in selections.items()
                    }
                    k = calib.get((tname, col))
                    if k is not None:
                        ref["estimators"][col + CALIB_SUFFIX] = {
                            s: low_energy_score(true, extra[col] / k, m, **kw)
                            for s, m in selections.items()
                        }
            with open(os.path.join(self.save_path, "reco_reference.json"), "w") as f:
                json.dump(ref, f, indent=2)
            self._reco_reference_written = True
        return row

    def _reco_calibration(self, val_tgt) -> Dict[tuple, float]:
        """(target, reco column) -> calibration constant k, for the standard estimators that the
        energy-dependence figures show calibrated (est / k instead of est). Computed once, on the
        validation set, and cached (it does not depend on the model).

        Config (optional): "reco_calibration" {column: "auto" | number}; default
        {"shwCalE": "auto"}. "auto" = energy_plots.calibration_factor on passAnaFull (all
        validation events if passAnaFull is not an eval column): the median over 0.05 GeV
        bins in true 0.3-1.5 GeV of the per-bin median of est / true. A number fixes k.
        {} switches the calibration off (raw estimators, as before 2026-12).
        """
        if hasattr(self, "_reco_calib_cache"):
            return self._reco_calib_cache
        cal_cfg = self.input_d.get("reco_calibration", DEFAULT_RECO_CALIBRATION)
        reco_cfg = self.input_d.get("reco_comparison", DEFAULT_RECO_ESTIMATORS)
        extra = self._valid_eval_columns()
        n_valid = len(val_tgt)
        mask, where = None, "all validation events"
        if "passAnaFull" in extra and len(extra["passAnaFull"]) == n_valid:
            mask, where = extra["passAnaFull"] > 0.5, "passAnaFull"
        out: Dict[tuple, float] = {}
        for j, name in enumerate(self.input_d["target"]):
            for col in reco_cfg.get(name, []):
                if col not in cal_cfg or col not in extra or len(extra[col]) != n_valid:
                    continue
                spec = cal_cfg[col]
                if spec == "auto":
                    k = calibration_factor(val_tgt[:, j].astype(np.float64), extra[col], mask)
                    how = f"median response est/true over 0.05 GeV bins in 0.3-1.5 GeV, {where}"
                else:
                    k, how = float(spec), "fixed in the config"
                if math.isfinite(k) and k > 0:
                    out[(name, col)] = float(k)
                    print(f"[INFO] {col} vs {name}: calibration k = {k:.4f} ({how}); "
                          f"the energy-dependence figures show {col} / k")
                else:
                    print(f"[WARN] {col} vs {name}: no calibration constant (k = {k}); shown raw")
        self._reco_calib_cache = out
        return out

    def _valid_eval_columns(self) -> Dict[str, np.ndarray]:
        """Raw config "eval_columns" of the validation set (row order = validloader order,
        which does not shuffle), as name -> float array. Read once and cached."""
        if not hasattr(self, "_valid_extra_cache"):
            cols: Dict[str, np.ndarray] = {}
            extra = getattr(self.validloader.dataset, "extra", None)
            if extra is not None and getattr(extra, "width", 0) > 0:
                for name in extra.columns:
                    cols[name] = extra[name].to_numpy().astype(np.float64)
            self._valid_extra_cache = cols
        return self._valid_extra_cache

    def _plot_energy_dependence(self, epoch_pos, val_out, val_tgt):
        """Per target, binned in true energy: median percent error of the model and of the
        standard reco estimators on the validation set, as 1D histograms with asymmetric
        interquartile-range (25th-75th percentile) error bars.

        Three figures per target, overwritten every epoch (like loss.png):
            save_path/energy_dependence_<target>.png        full range, 0 to max true energy
            save_path/energy_dependence_<target>_lowE.png   0-1.5 GeV, finer bins
            save_path/energy_dependence_<target>_focus.png  0.2-1.5 GeV, same fine bins
        The binned numbers of all epochs so far are written to energy_dependence.csv (column
        "range" = full / lowE / focus).
        Standard estimators listed in "reco_calibration" (default: shwCalE) are drawn
        calibrated, as est / k (see _reco_calibration); their CSV estimator name is
        <column>_calib and k is in reco_reference.json ("calibration").
        Config (optional): "reco_comparison" {target: [eval column, ...]},
        "reco_calibration" {column: "auto" | k},
        "energy_bins" {target: [full-range bin edges in GeV]},
        "energy_bins_lowE" {target: [low-energy bin edges in GeV]} and
        "energy_bins_focus" {target: [focus bin edges in GeV]}.
        """
        extra = self._valid_eval_columns()
        reco_cfg = self.input_d.get("reco_comparison", DEFAULT_RECO_ESTIMATORS)
        calib = self._reco_calibration(val_tgt)
        bins_cfg = {
            "full": self.input_d.get("energy_bins", {}),
            "lowE": self.input_d.get("energy_bins_lowE", {}),
            "focus": self.input_d.get("energy_bins_focus", {}),
        }
        if not hasattr(self, "_energy_bin_edges"):
            self._energy_bin_edges: Dict[tuple, np.ndarray] = {}

        n_valid = len(val_tgt)
        selections = {"all validation events": np.ones(n_valid, dtype=bool)}
        if "passAnaFull" in extra and len(extra["passAnaFull"]) == n_valid:
            selections["passAnaFull (analysis selection)"] = extra["passAnaFull"] > 0.5

        rows = []
        for j, name in enumerate(self.input_d["target"]):
            true = val_tgt[:, j].astype(np.float64)
            estimators = {"transformer": val_out[:, j].astype(np.float64)}
            labels: Dict[str, str] = {}
            for col in reco_cfg.get(name, []):
                if col in extra and len(extra[col]) == n_valid:
                    k = calib.get((name, col))
                    if k is None:
                        estimators[col] = extra[col]
                    else:   # calibrated: est / k (CSV estimator name <col>_calib)
                        estimators[col + CALIB_SUFFIX] = extra[col] / k
                        labels[col + CALIB_SUFFIX] = calibrated_label(col, k)
                elif not getattr(self, "_warned_missing_reco", False):
                    print(f"[WARN] reco estimator '{col}' for {name} is not in eval_columns; skipped")
            safe = name.replace("/", "_").replace(" ", "_")
            for range_label, suffix, auto_edges, y_clip in (
                ("full", "", lambda: full_range_bin_edges(true), None),
                ("lowE", "_lowE", low_energy_bin_edges, None),
                ("focus", "_focus", focus_bin_edges, FOCUS_Y_CLIP_PCT),
            ):
                # bins are fixed at the first call so that the epochs in the CSV are comparable
                key = (name, range_label)
                if key not in self._energy_bin_edges:
                    cfg = bins_cfg[range_label]
                    self._energy_bin_edges[key] = (
                        np.asarray(cfg[name], dtype=float) if name in cfg else auto_edges()
                    )
                rows += plot_energy_dependence(
                    true, estimators, selections, self._energy_bin_edges[key],
                    os.path.join(self.save_path, f"energy_dependence_{safe}{suffix}.png"),
                    target=name, epoch=epoch_pos, range_label=range_label, y_clip=y_clip,
                    labels=labels,
                )
        self._warned_missing_reco = True

        # kept in memory and rewritten whole, like training_history.csv
        if not hasattr(self, "_energy_dependence_rows"):
            self._energy_dependence_rows: List[Dict] = []
        self._energy_dependence_rows += rows
        pd.DataFrame(self._energy_dependence_rows).to_csv(
            os.path.join(self.save_path, "energy_dependence.csv"), index=False
        )

    # ------------------------------------------------------------------
    # core training loops – LCL + PredInvMass
    # ------------------------------------------------------------------

    def train_LCL_wPredInvMass(self):
        """Hybrid loss training with richer analytics."""
        if (log_target_columns(self.input_d) or self.input_d.get("weight_per_target", False)
                or self.selection_metric or self.ema is not None or self.lr_schedule is not None
                or self.resume or self.amp_bf16):
            raise NotImplementedError(
                "target_transform 'log', weight_per_target, model_selection, ema, lr_schedule, "
                "resume and amp are only supported "
                "by train_LCL (the invariant-mass term assumes outputs in GeV and one weight per "
                "event; the low-energy metrics are computed by train_LCL's per-epoch monitoring)"
            )
        loss_kwargs = self.input_d["loss"]["kwargs"]
        base_loss_names = loss_kwargs["base_loss_names"]
        coeffs = loss_kwargs["coefficients"]
        n_vars = len(base_loss_names)

        for epoch in range(self.epochs):
            a_val = alpha(epoch)
            b_val = beta(epoch)
            self.alpha_list.append(a_val)
            self.beta_list.append(b_val)

            # ------------------- training -------------------
            self.net.train()
            epoch_total_loss = []
            comp_sum = torch.zeros(n_vars, device=self.gpu_device)
            pm_sum = 0.0
            aLCL_sum = 0.0
            bPM_sum = 0.0

            for batch_idx, batch in enumerate(self.trainloader):
                vec, sca, msk, tgt, wgt = [x.to(self.gpu_device) for x in batch]
                out = self.net.forward(vec, sca, msk)

                lcl_loss = linear_combination_loss(out, tgt, weight=wgt, **loss_kwargs)
                pm_loss = abs_invariant_mass_squared_prediction_loss(out, weight=wgt)
                total_loss = a_val * lcl_loss + b_val * pm_loss

                # per component contribution of LCL (for diagnostics)
                for j, (name, coef) in enumerate(zip(base_loss_names, coeffs)):
                    comp_sum[j] += (
                        coef
                        * loss_function[name](out[:, j], tgt[:, j], weight_column(wgt, j))
                        .detach()
                    )

                # step
                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()

                epoch_total_loss.append(total_loss.detach())
                pm_sum += pm_loss.detach()
                aLCL_sum += (a_val * lcl_loss).detach()
                bPM_sum += (b_val * pm_loss).detach()

                if batch_idx % self.print_interval == 0:
                    print(f"Epoch: {epoch}, batch: {batch_idx} Loss: {total_loss:0.4f}")

            # epoch aggregates (train)
            n_train_batches = len(self.trainloader)
            self.train_loss_list_per_epoch.append(torch.mean(torch.tensor(epoch_total_loss)))
            self.train_comp_loss_per_epoch.append(comp_sum / n_train_batches)
            self.train_pred_mass_per_epoch.append(pm_sum / n_train_batches)
            self.train_alpha_LCL_per_epoch.append(aLCL_sum / n_train_batches)
            self.train_beta_PM_per_epoch.append(bPM_sum / n_train_batches)

            # ------------------- validation -------------------
            self.net.eval()
            epoch_val_loss = []
            comp_val_sum = torch.zeros(n_vars, device=self.gpu_device)
            pm_val_sum = 0.0
            aLCL_val_sum = 0.0
            bPM_val_sum = 0.0

            with torch.no_grad():
                for batch_idx, batch in enumerate(self.validloader):
                    vec, sca, msk, tgt, wgt = [x.to(self.gpu_device) for x in batch]
                    out = self.net.forward(vec, sca, msk)

                    lcl_loss = linear_combination_loss(out, tgt, weight=wgt, **loss_kwargs)
                    pm_loss = abs_invariant_mass_squared_prediction_loss(out, weight=wgt)
                    total_loss = a_val * lcl_loss + b_val * pm_loss

                    for j, (name, coef) in enumerate(zip(base_loss_names, coeffs)):
                        comp_val_sum[j] += (
                            coef
                            * loss_function[name](out[:, j], tgt[:, j], weight_column(wgt, j))
                            .detach()
                        )

                    epoch_val_loss.append(total_loss.detach())
                    pm_val_sum += pm_loss.detach()
                    aLCL_val_sum += (a_val * lcl_loss).detach()
                    bPM_val_sum += (b_val * pm_loss).detach()

            n_val_batches = len(self.validloader)
            self.valid_loss_list_per_epoch.append(torch.mean(torch.tensor(epoch_val_loss)))
            self.valid_comp_loss_per_epoch.append(comp_val_sum / n_val_batches)
            self.valid_pred_mass_per_epoch.append(pm_val_sum / n_val_batches)
            self.valid_alpha_LCL_per_epoch.append(aLCL_val_sum / n_val_batches)
            self.valid_beta_PM_per_epoch.append(bPM_val_sum / n_val_batches)

            # ------------------- checkpoint & plots -------------------
            should_stop = self._checkpoint_and_plot(epoch, scheme="Hybrid", n_vars=n_vars)
            if should_stop:
                break

        self._finalize_checkpoint_layout()

        if self.logger:
            self.logger.close()

    # ------------------------------------------------------------------
    # helper – model checkpoint + plotting
    # ------------------------------------------------------------------

    def _write_checkpoint_metadata(self):
        """Persist compact checkpoint/training status metadata for reproducibility."""
        best_filename = "best_model.zip" if os.path.exists(os.path.join(self.save_path, "best_model.zip")) else None
        last_filename = "last_model.zip" if os.path.exists(os.path.join(self.save_path, "last_model.zip")) else None

        latest_filename = last_filename or best_filename
        latest_epoch = self.last_model_epoch if last_filename is not None else self.best_model_epoch
        latest_val_loss = (
            self.last_model_val_loss
            if last_filename is not None
            else self.best_model_val_loss
        )

        metadata = {
            "best_model": {
                "epoch": self.best_model_epoch,
                "validation_loss": self.best_model_val_loss,
                "filename": best_filename,
                "selection_metric": self.selection_metric or "valid_loss",
                "selection_smooth_epochs": self.selection_smooth if self.selection_metric else 1,
                "selection_value": (
                    self.best_model_selection_value if self.selection_metric else self.best_model_val_loss
                ),
            },
            "last_model": {
                "epoch": self.last_model_epoch,
                "validation_loss": self.last_model_val_loss,
                "filename": last_filename,
            },
            "latest_checkpoint": {
                "epoch": latest_epoch,
                "validation_loss": latest_val_loss,
                "filename": latest_filename,
            },
            "keep_last_n_epoch_checkpoints": self.keep_last_n_epoch_checkpoints,
            "retained_last_model_epoch_checkpoints": self._epoch_checkpoint_history,
            "early_stopping": {
                "enabled": self.early_stopping_enabled,
                "window": self.early_stopping_window,
                "min_delta_pct": self.early_stopping_min_delta_pct,
                "triggered": self.early_stop_triggered,
                "triggered_epoch": self.early_stop_epoch,
            },
        }
        with open(os.path.join(self.save_path, "checkpoint_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

    def _finalize_checkpoint_layout(self):
        """Keep best_model.zip canonical; keep last_model.zip only when it differs."""
        if self.best_model_epoch is not None and self.last_model_epoch == self.best_model_epoch:
            last_model_path = os.path.join(self.save_path, "last_model.zip")
            if os.path.exists(last_model_path):
                os.remove(last_model_path)
        self._write_checkpoint_metadata()

    def _selection_series(self) -> List[float]:
        """Per-epoch values that best_model and early stopping minimise: the validation loss,
        or (with "model_selection") the configured training_history column, averaged over the
        last smooth_epochs epochs. NaN entries (e.g. no populated bin) never win."""
        if not self.selection_metric:
            return [float(x.detach().cpu().item()) for x in self.valid_loss_list_per_epoch]
        hist = getattr(self, "epoch_history", [])
        if hist and self.selection_metric not in hist[-1]:
            raise KeyError(
                f"model_selection.metric {self.selection_metric!r} is not a training_history column; "
                f"available lowE columns: {[k for k in hist[-1] if k.startswith('lowE_')]}"
            )
        raw = [float(h[self.selection_metric]) for h in hist]
        k = self.selection_smooth
        return [float(np.mean(raw[max(0, i - k + 1): i + 1])) for i in range(len(raw))]

    def _should_early_stop(self) -> bool:
        """
        Trigger early stopping when validation loss improvement over the recent
        window is smaller than the configured percentage.
        """
        if not self.early_stopping_enabled:
            return False
        series = self._selection_series()
        if len(series) < self.early_stopping_window:
            return False

        recent = series[-self.early_stopping_window :]
        if not all(math.isfinite(v) for v in recent):
            return False
        first = recent[0]
        best = min(recent)
        baseline = max(abs(first), 1e-12)
        improvement_pct = ((first - best) / baseline) * 100.0
        return improvement_pct < self.early_stopping_min_delta_pct

    def _checkpoint_and_plot(self, epoch: int, scheme: str, n_vars: int, plot: bool = True) -> bool:
        # stdout
        print(
            f"Epoch: {epoch}, train_loss: {self.train_loss_list_per_epoch[-1]:0.4f}, "
            f"valid_loss: {self.valid_loss_list_per_epoch[-1]:0.4f}"
        )

        current_val_loss = float(self.valid_loss_list_per_epoch[-1].detach().cpu().item())

        # Always write the latest model checkpoint for recovery/resume-style workflows.
        torch.save(self._eval_net().state_dict(), os.path.join(self.save_path, "last_model.zip"))
        self.last_model_epoch = epoch
        self.last_model_val_loss = current_val_loss

        # Optional rolling epoch-specific "last" checkpoints.
        if self.keep_last_n_epoch_checkpoints > 0:
            epoch_ckpt_name = f"last_model_epoch_{epoch:04d}.zip"
            epoch_ckpt_path = os.path.join(self.save_path, epoch_ckpt_name)
            torch.save(self._eval_net().state_dict(), epoch_ckpt_path)
            self._epoch_checkpoint_history.append(epoch_ckpt_name)
            while len(self._epoch_checkpoint_history) > self.keep_last_n_epoch_checkpoints:
                stale = self._epoch_checkpoint_history.pop(0)
                stale_path = os.path.join(self.save_path, stale)
                if os.path.exists(stale_path):
                    os.remove(stale_path)

        # best model tracking (validation loss, or the configured model_selection metric)
        series = self._selection_series()
        current_sel = series[-1] if series else current_val_loss
        if math.isfinite(current_sel) and current_sel < self.best_val_loss_sentinel:
            self.best_val_loss_sentinel = current_sel
            self.best_model_epoch = epoch
            self.best_model_val_loss = current_val_loss
            self.best_model_selection_value = current_sel
            torch.save(self._eval_net().state_dict(), os.path.join(self.save_path, "best_model.zip"))
            what = self.selection_metric or "validation loss"
            print(f"model saved with best {what}: {self.best_val_loss_sentinel:0.4f}")

        # Keep metadata up to date on every epoch.
        self._write_checkpoint_metadata()

        # prepare metrics dict for plotting
        metrics: Dict[str, List] = {
            "Training Loss Total": self.train_loss_list_per_epoch,
            "Validation Loss Total": self.valid_loss_list_per_epoch,
        }

        # component curves
        for j in range(n_vars):
            metrics[f"Train: Var. {j}"] = [x[j].item() for x in self.train_comp_loss_per_epoch]
            #metrics[f"valid_var_{j}"] = [x[j].item() for x in self.valid_comp_loss_per_epoch]

        if scheme == "Hybrid":
            metrics.update(
                {
                    "$\\alpha$": self.alpha_list,
                    "$\\beta$": self.beta_list,
                    "Train: Pred. $m_{\\nu}^{2}$": self.train_pred_mass_per_epoch,
                    #"valid_predInvMass": self.valid_pred_mass_per_epoch,
                    "Train: $\\alpha \\cdot $LCL($p_{\\mu}$)": self.train_alpha_LCL_per_epoch,
                    #"valid_alpha*LCL": self.valid_alpha_LCL_per_epoch,
                    "Train: $\\beta \\cdot m_{\\nu}^{2}$": self.train_beta_PM_per_epoch,
                    #"valid_beta*PM": self.valid_beta_PM_per_epoch,
                }
            )

        # one canvas – many lines (train_LCL draws loss.png in _record_epoch instead)
        if plot:
            plot_loss(metrics, self.save_path, logy=False)

        if self._should_early_stop():
            self.early_stop_triggered = True
            self.early_stop_epoch = epoch
            print(
                "Early stopping triggered: validation loss improvement over the "
                f"last {self.early_stopping_window} epoch(s) is below "
                f"{self.early_stopping_min_delta_pct:.4f}%"
            )
            self._write_checkpoint_metadata()
            return True
        return False

    # ------------------------------------------------------------------
    # eval (unchanged)
    # ------------------------------------------------------------------

    def eval(self):
        self.net.to(self.gpu_device)
        best_ckpt = os.path.join(self.save_path, "best_model.zip")
        last_ckpt = os.path.join(self.save_path, "last_model.zip")
        if os.path.exists(best_ckpt):
            model_to_load = best_ckpt
        elif os.path.exists(last_ckpt):
            print("[WARN] best_model.zip not found; falling back to last_model.zip for evaluation.")
            model_to_load = last_ckpt
        else:
            raise FileNotFoundError(
                f"No checkpoint available for eval in {self.save_path}. "
                "Expected best_model.zip or last_model.zip."
            )

        self.net.load_state_dict(
            torch.load(model_to_load, map_location=torch.device("cpu"), weights_only=True)
        )
        self.net.eval()

        trueval, prediction = [], []
        # Make sure eval does not build graphs and uses lean CUDA paths
        with torch.inference_mode():
            for batch in self.testloader:
                vec, sca, msk, tgt = [x.to(self.gpu_device) for x in batch[:4]]
                out = to_physical(self.net.forward(vec, sca, msk), self.input_d)  # GeV
                trueval.append(tgt.detach().cpu().numpy())
                prediction.append(out.detach().cpu().numpy())

        np.savez(os.path.join(self.save_path, "result.npz"), trueval=np.concatenate(trueval), prediction=np.concatenate(prediction))

        # save true and predicted target variables to df 
        true_arr = np.concatenate(trueval, axis=0)
        pred_arr = np.concatenate(prediction, axis=0)
        
        target = self.input_d["target"]
        truevars = [f"true_{x}" for x in target]
        predvars = [f"pred_{x}" for x in target]
        
        truevars_df = pd.DataFrame(true_arr, columns=truevars)
        predvars_df = pd.DataFrame(pred_arr, columns=predvars)
        df = pd.concat([truevars_df, predvars_df], axis=1)
        
        # add tag column
        model_phys_name = self.input_d["model_phys_name"]
        df[model_phys_name] = -999999
        
        df.to_csv(os.path.join(self.save_path, "result.csv"), index=False)

        # Raw config "eval_columns" of the test set, row for row in the order of result.npz
        # (the test loader does not shuffle), so predictions can be split by selection, sample
        # and run/subrun/evt.
        extra = getattr(self.testloader.dataset, "extra", None)
        if extra is not None and getattr(extra, "width", 0) > 0:
            extra_path = os.path.join(self.save_path, "test_eval_columns.parquet")
            extra.write_parquet(extra_path)
            print("eval columns of the test set saved to", extra_path)

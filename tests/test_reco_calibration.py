"""Calibrated standard estimator in the energy-dependence figures (torch-free).

Checks that the calibration computed on events during training (energy_plots.calibration_factor,
est / k) and the one the CSV redraw script applies to an old CSV holding the raw column
(exact percentile transform) give the same k and the same binned numbers.

    python -m unittest tests/test_reco_calibration.py
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ep = _load("energy_plots", ROOT / "transformer_ee/train/energy_plots.py")
redraw_mod = _load("energy_dependence_from_csv", ROOT / "plotting/energy_dependence_from_csv.py")


def _synthetic(n=200_000, seed=1):
    rng = np.random.default_rng(seed)
    true = rng.uniform(0.05, 3.0, n)
    reco = true * 1.095 * (1 + 0.05 * rng.standard_normal(n))     # +9.5 % offset, 5 % spread
    model = true * (1 + 0.04 * rng.standard_normal(n))
    pass_ana = rng.random(n) < 0.3
    return true, reco, model, pass_ana


class RecoCalibration(unittest.TestCase):
    def test_factor_recovers_offset(self):
        true, reco, _, sel = _synthetic()
        k = ep.calibration_factor(true, reco, sel)
        self.assertAlmostEqual(k, 1.095, delta=0.003)
        # calibrated estimator has ~zero median bias in 0.3-1.5 GeV
        sc = ep.low_energy_score(true, reco / k, sel)
        self.assertLess(sc["abs_bias"], 0.5)

    def test_percentile_transform_is_exact(self):
        true, reco, _, _ = _synthetic(50_000)
        edges = ep.focus_bin_edges()
        raw = ep.binned_median_pct_error(true, reco, edges)
        cal = ep.binned_median_pct_error(true, reco / 1.0953, edges)
        for key in ("median_pct_err", "q25_pct_err", "q75_pct_err"):
            np.testing.assert_allclose(ep.calibrate_pct_err(raw[key], 1.0953), cal[key], atol=1e-9)

    def test_csv_redraw_matches_training(self):
        """Old CSV (raw shwCalE rows) redrawn with --calibrate == figure drawn from events."""
        true, reco, model, sel = _synthetic()
        sels = {"all validation events": np.ones_like(sel), "passAnaFull (analysis selection)": sel}
        k = ep.calibration_factor(true, reco, sel)
        with tempfile.TemporaryDirectory() as tmp:
            rows_raw = ep.plot_energy_dependence(
                true, {"transformer": model, "shwCalE": reco}, sels, ep.low_energy_bin_edges(),
                os.path.join(tmp, "raw.png"), target="trueLepE", epoch=1, range_label="lowE")
            rows_cal = ep.plot_energy_dependence(
                true, {"transformer": model, "shwCalE_calib": reco / k}, sels, ep.focus_bin_edges(),
                os.path.join(tmp, "cal.png"), target="trueLepE", epoch=1, range_label="focus",
                labels={"shwCalE_calib": ep.calibrated_label("shwCalE", k)})
            pd.DataFrame(rows_raw).to_csv(os.path.join(tmp, "energy_dependence.csv"), index=False)
            df = pd.read_csv(os.path.join(tmp, "energy_dependence.csv"))
            k_csv = redraw_mod.csv_calibration_factor(df, 1.0, "trueLepE", "shwCalE")
            self.assertAlmostEqual(k_csv, k, places=12)
            out = redraw_mod.redraw(tmp, epoch="last", lo=0.2, hi=1.5, source="lowE",
                                    suffix="_focus", targets=None, out_dir=tmp, y_clip=40.0)
            self.assertEqual(len(out), 1)
            # compare the calibrated numbers the redraw used with the event-level ones
            cal = pd.DataFrame(rows_cal)
            cal = cal[cal["estimator"] == "shwCalE_calib"]
            raw = df[(df["estimator"] == "shwCalE") & (df["bin_lo"] >= 0.2 - 1e-9)]
            for key in ("median_pct_err", "q25_pct_err", "q75_pct_err"):
                np.testing.assert_allclose(
                    ep.calibrate_pct_err(raw[key].to_numpy(), k_csv), cal[key].to_numpy(),
                    atol=1e-6, equal_nan=True)


if __name__ == "__main__":
    unittest.main()

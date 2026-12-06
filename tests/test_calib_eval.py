"""calib_eval.py on synthetic data (torch-free; runs on the GPVM).

    python -m unittest tests/test_calib_eval.py
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import calib_eval as ce  # noqa: E402

SCALARS = ["lowGain", "remPngCalE", "nHit", "calE", "orphCalE", "mode", "trueE", "trueLepE", "shwCalE",
           "nueRecoLepE", "nueRecoE", "nPng", "shwEFrac", "vtxE", "gap", "theta", "passAnaPresel",
           "passAnaFull", "run", "subrun", "evt", "subevt", "sampleID", "fluxWgt", "xsecWgt",
           "isNuoneSig", "isNueCC", "isNumuCC", "isNC"]
HEADER = SCALARS + ["png.calE", "png.len"]


def row(run, subrun, evt, subevt, trueE, trueLepE, shw, presel=1, full=1, theta=0.02, vtxE=0.005):
    d = dict.fromkeys(SCALARS, "0")
    d.update({"run": str(run), "subrun": str(subrun), "evt": str(evt), "subevt": str(subevt),
              "trueE": trueE, "trueLepE": trueLepE, "shwCalE": f"{shw:.6g}", "nueRecoLepE": f"{shw:.6g}",
              "theta": str(theta), "vtxE": str(vtxE), "shwEFrac": "0.95", "gap": "1",
              "passAnaPresel": str(presel), "passAnaFull": str(full), "fluxWgt": "1", "xsecWgt": "1",
              "isNuoneSig": "1", "nPng": "2"})
    return ",".join(d[c] for c in SCALARS) + f',"{shw:.6g},0.01","10,2"'


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(HEADER) + "\n")
        for r in rows:
            f.write(r + "\n")


class Physics(unittest.TestCase):
    def test_counting_closure_tech_note(self):
        mu = ce.counting_mu90(68.11, 836.59, [31.05, 77.58])
        self.assertAlmostEqual(mu, 1.290, places=3)
        self.assertAlmostEqual(ce.mu90(np.array([68.11]), np.array([[836.59 + 31.05 ** 2 + 77.58 ** 2]])), mu, places=6)

    def test_two_bins_correlated_equals_one_bin(self):
        S, B, sig = 68.11, 836.59, 83.6
        one = ce.mu90(np.array([S]), np.array([[B + sig ** 2]]))
        V = np.diag([B / 2, B / 2]) + (sig ** 2 / 4) * np.ones((2, 2))
        two = ce.mu90(np.array([S / 2, S / 2]), V)
        self.assertAlmostEqual(one, two, places=6)

    def test_knumm(self):
        e_nu, el = 2.0, 0.5
        t = el - ce.M_E
        g_v, g_a = 2 * 0.2313 - 0.5, -0.5
        sm = ce.G_F ** 2 * 1e-10 * ce.M_E / (2 * ce._PI) * (
            (g_v + g_a) ** 2 + (g_v - g_a) ** 2 * (1 - t / e_nu) ** 2 + (g_a ** 2 - g_v ** 2) * ce.M_E * t / e_nu ** 2)
        mm = ce._PI * ce.ALPHA ** 2 / ce.M_E ** 2 * (1 / t - 1 / e_nu) * 1e-18
        self.assertAlmostEqual(float(ce.knumm([e_nu], [el])[0]), mm / sm, places=12)
        self.assertEqual(float(ce.knumm([1.0], [1.5])[0]), 0.0)          # above kinematic limit
        w = ce.knumm([2.0, 2.0], [0.4, 1.2])
        self.assertGreater(w[0], w[1])                                    # rises towards low T

    def test_scale_vector_string(self):
        self.assertEqual(ce.scale_vector_string("1,2.5", 1.05), "1.05,2.625")
        self.assertEqual(ce.scale_vector_string("0.4", 0.95), "0.38")
        self.assertEqual(ce.scale_vector_string("", 1.05), "")
        self.assertTrue(np.isnan(ce.scale_vector_string(float("nan"), 1.05)))


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        for v in ce.VARIANTS:
            os.makedirs(os.path.join(d, v))
        # nominal: 6 events in run 1, subruns 1-2, plus one in (1, 9) that has no shifted file
        nominal = [row(1, 1, e, 0, f"1.{e}", f"0.{e + 3}", 0.4 + 0.1 * e) for e in range(1, 4)] + \
                  [row(1, 2, e, 0, f"2.{e}", f"0.{e + 4}", 0.5 + 0.1 * e) for e in range(1, 4)] + \
                  [row(1, 9, 1, 0, "3.1", "0.9", 1.0)]
        write_csv(os.path.join(d, "nominal", "a.1_of_2.csv"), nominal[:4])
        write_csv(os.path.join(d, "nominal", "a.2_of_2.csv"), nominal[4:])
        up = [row(1, 1, e, 0, f"1.{e}", f"0.{e + 3}", 1.05 * (0.4 + 0.1 * e)) for e in range(1, 4)] + \
             [row(1, 2, e, 5, f"2.{e}", f"0.{e + 4}", 1.05 * (0.5 + 0.1 * e)) for e in (1, 2)] + \
             [row(1, 2, 7, 0, "9.9", "0.77", 0.6)]                          # no nominal twin; evt 3 vanished
        down = [row(1, 1, e, 0, f"1.{e}", f"0.{e + 3}", 0.95 * (0.4 + 0.1 * e), full=0 if e == 1 else 1)
                for e in range(1, 4)] + \
               [row(1, 2, e, 0, f"2.{e}", f"0.{e + 4}", 0.95 * (0.5 + 0.1 * e)) for e in range(1, 4)] + \
               [row(1, 2, 3, 1, "2.3", "0.7", 0.66)]                         # duplicate truth key
        write_csv(os.path.join(d, "calibup", "b.1_of_1.csv"), up)
        write_csv(os.path.join(d, "calibdown", "c.1_of_1.csv"), down)
        # test keys: events (1,1,1..3) and (1,2,1); (1,2,2) with a wrong shwCalE
        tk = pl.DataFrame({"run": [1, 1, 1, 1, 1], "subrun": [1, 1, 1, 2, 2], "evt": [1, 2, 3, 1, 2],
                           "subevt": [0] * 5, "shwCalE": [0.5, 0.6, 0.7, 0.6, 0.9],
                           "trueLepE": [0.4, 0.5, 0.6, 0.5, 0.6], "test_row_M": [10, 11, 12, 13, 14]})
        self.tk_path = os.path.join(d, "testkeys.parquet")
        tk.write_parquet(self.tk_path)

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, *extra):
        d = self.tmp.name
        ce.main(["build", "--sample", "toy", "--nominal", os.path.join(d, "nominal", "*.csv"),
                 "--calibup", os.path.join(d, "calibup", "*.csv"),
                 "--calibdown", os.path.join(d, "calibdown", "*.csv"), "--out", os.path.join(d, "out"), *extra])
        with open(os.path.join(d, "out", "build_report_toy.json"), encoding="utf-8") as f:
            return json.load(f), pl.read_parquet(os.path.join(d, "out", "table_toy.parquet"))

    def test_all_events(self):
        rep, t = self._build("--csv")
        self.assertEqual(rep["run_subruns"]["common"], 2)                # (1,9) dropped
        self.assertEqual(rep["dropped_duplicate_truth_key"]["calibdown"], 2)
        self.assertEqual(rep["matching"]["calibup"]["matched"], 5)       # evt (1,2,3) vanished
        self.assertEqual(rep["matching"]["calibup"]["shifted_without_nominal_twin"], 1)
        self.assertEqual(rep["matching"]["calibdown"]["matched"], 5)    # only the duplicated key drops
        nom = t.filter(pl.col("variant") == "nominal")
        self.assertEqual(nom.height, 6)
        up = t.filter((pl.col("variant") == "calibup") & (pl.col("match_id") >= 0))
        j = nom.join(up, on="match_id", suffix="_u")
        np.testing.assert_allclose(j["shwCalE_u"].to_numpy() / j["shwCalE"].to_numpy(), 1.05, rtol=1e-5)
        csv_rows = sum(1 for _ in open(os.path.join(self.tmp.name, "out", "eval_toy_nominal.csv"))) - 1
        self.assertEqual(csv_rows, 6)
        df = pl.read_csv(os.path.join(self.tmp.name, "out", "eval_toy_calibup.csv"), infer_schema_length=0)
        self.assertIn("match_id", df.columns)
        self.assertEqual(df.height, 6)

    def test_csv_overwrite(self):
        self._build("--csv")
        out = os.path.join(self.tmp.name, "out", "eval_toy_nominal.csv")
        with open(out, "w", encoding="utf-8") as f:          # stale/partial CSV from an earlier run
            f.write("stale\n")
        with self.assertRaises(SystemExit):                    # refuses without --overwrite
            self._build("--csv")
        self._build("--csv", "--overwrite")
        self.assertEqual(sum(1 for _ in open(out)) - 1, 6)
        self.assertFalse(os.path.exists(out + ".tmp"))

    def test_testkeys_mode(self):
        rep, t = self._build("--testkeys", self.tk_path)
        self.assertEqual(rep["testsplit"]["key_matches"], 5)
        self.assertEqual(rep["testsplit"]["one_to_one"], 4)               # wrong shwCalE rejected
        nom = t.filter(pl.col("variant") == "nominal")
        self.assertEqual(sorted(nom["test_row_M"].to_list()), [10, 11, 12, 13])
        self.assertEqual(t.filter(pl.col("match_id") < 0).height, 0)      # unmatched shifted dropped

    def test_response_and_cutflow(self):
        self._build()
        d = self.tmp.name
        out = os.path.join(d, "resp")
        ce.main(["response", "--table", os.path.join(d, "out", "table_toy.parquet"), "--out", out])
        bins = pl.read_csv(os.path.join(out, "response_matched_toy.csv"))
        # min_count 20 hides per-bin medians in this toy; check the raw ratios instead
        t = pl.read_parquet(os.path.join(d, "out", "table_toy.parquet"))
        pr = ce._pairs(t, "calibup", ["shwCalE", "passAnaFull"])
        np.testing.assert_allclose(pr["shwCalE_s"].to_numpy() / pr["shwCalE"].to_numpy(), 1.05, rtol=1e-5)
        self.assertGreater(bins.height, 0)
        with open(os.path.join(out, "response_summary_toy.json"), encoding="utf-8") as f:
            s = json.load(f)
        self.assertEqual(s["migration"]["calibdown"]["lost"], 1)
        ce.main(["cutflow", "--table", os.path.join(d, "out", "table_toy.parquet"), "--out", out])
        with open(os.path.join(out, "cutflow_toy.json"), encoding="utf-8") as f:
            c = json.load(f)
        self.assertTrue(c["closure_ok"])
        self.assertEqual(c["flips"]["calibdown"]["passAnaFull"]["lost"]["n"], 1)


class Response(unittest.TestCase):
    def test_binned_quantiles_five_percent(self):
        rng = np.random.default_rng(1)
        t = rng.uniform(0.3, 1.5, 5000)
        rho = np.full_like(t, 5.0)
        rows = ce.binned_quantiles(t, rho, ce.RESP_EDGES)
        s = ce._summary(rows)
        self.assertAlmostEqual(s["mean_R"], 5.0)
        self.assertAlmostEqual(s["nonuniformity"], 0.0)
        self.assertAlmostEqual(s["mean_spread"], 0.0)

    def test_attribute_flips(self):
        n = {"shwCalE": np.array([0.31, 1.0, 1.0]), "theta": np.array([0.01, 0.07, 0.01]),
             "vtxE": np.array([0.01, 0.01, 0.0155]), "shwEFrac": np.full(3, 0.9), "gap": np.ones(3)}
        s = {"shwCalE": np.array([0.29, 1.05, 1.05]), "theta": np.array([0.01, 0.07, 0.01]),
             "vtxE": np.array([0.01, 0.01, 0.0163]), "shwEFrac": np.full(3, 0.9), "gap": np.ones(3)}
        lab = ce.attribute_flips(ce.eval_cuts(n), ce.eval_cuts(s), np.array([True, True, True]))
        self.assertEqual(lab[0], "window")
        self.assertEqual(lab[1], "etheta2")    # 1.0*0.0049 passes, 1.05*0.0049 fails
        self.assertEqual(lab[2], "vtxE")


class Sensitivity(unittest.TestCase):
    def test_end_to_end_toy(self):
        rng = np.random.default_rng(7)
        frames = []
        for sid, n in ((0, 6000), (1, 600), (2, 300)):
            tl = rng.uniform(0.3, 5.0, n) if sid != 1 else np.full(n, -0.5)
            te = np.abs(tl) + rng.uniform(0.5, 10.0, n)
            shw = np.abs(np.where(tl > 0, tl, rng.uniform(0.3, 5.0, n))) * 1.09 * (1 + 0.05 * rng.standard_normal(n))
            base = {"match_id": np.arange(n) + sid * 100000, "sampleID": np.full(n, sid), "trueE": te,
                    "trueLepE": tl, "fluxWgt": np.ones(n), "xsecWgt": np.ones(n), "isNuoneSig": np.full(n, float(sid == 0)),
                    "nueRecoLepE": shw, "passAnaPresel": np.ones(n), "passAnaFull": np.ones(n),
                    "run": np.ones(n, int), "subrun": np.ones(n, int), "evt": np.arange(n), "subevt": np.zeros(n, int)}
            for v, f in (("nominal", 1.0), ("calibup", 1.05), ("calibdown", 0.95)):
                frames.append(pl.DataFrame({**base, "shwCalE": shw * f, "variant": [v] * n, "sample": ["toy"] * n}))
        tmp = tempfile.TemporaryDirectory()
        p = os.path.join(tmp.name, "table_toy.parquet")
        pl.concat(frames).write_parquet(p)
        out = os.path.join(tmp.name, "sens")
        ce.main(["sensitivity", "--tables", p, "--out", out])
        with open(os.path.join(out, "sensitivity.json"), encoding="utf-8") as f:
            r = json.load(f)
        e = r["estimators"]["shwCalE_calib"]
        self.assertAlmostEqual(e["counting_technote"], 1.290, places=2)
        self.assertLess(e["binned_norm"], e["counting_technote"])
        self.assertLess(e["binned_stat"], e["binned_norm"] + 1e-9)
        self.assertEqual(len(r["resolution_scan"]["rows"]), 5)
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()

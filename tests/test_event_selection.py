"""event_selection (transformer_ee/utils/event_selection.py) on synthetic np_reader arrays.
torch-free: the transformer_ee packages are registered as bare namespaces so that their
__init__ files (which import torch) are not run.

    python -m unittest tests/test_event_selection.py
"""
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("transformer_ee", "transformer_ee.dataloader", "transformer_ee.utils"):
    if pkg not in sys.modules or not hasattr(sys.modules[pkg], "__path__"):
        m = types.ModuleType(pkg)
        m.__path__ = [str(ROOT / pkg.replace(".", "/"))]
        sys.modules[pkg] = m

from transformer_ee.utils import event_selection as es          # noqa: E402
from transformer_ee.dataloader import np_reader                 # noqa: E402
from transformer_ee.utils.weights import TargetSpectrumWeights  # noqa: E402


def synthetic_arrays(n=20_000, seed=3):
    rng = np.random.default_rng(seed)
    lep = rng.uniform(0.05, 5.0, n).astype(np.float32)
    lep[rng.random(n) < 0.2] = -0.5                    # no true electron
    shw = (np.abs(lep) * 1.1 * (1 + 0.06 * rng.standard_normal(n))).astype(np.float32)
    shw[:5] = np.nan
    calE = (shw * 1.2).astype(np.float32)
    n_prong = rng.integers(1, 4, n)
    offsets = np.concatenate([[0], np.cumsum(n_prong)]).astype(np.int64)
    vec = rng.standard_normal((offsets[-1], 2)).astype(np.float32)
    return {
        "vec_values": vec, "offsets": offsets,
        "scalars": np.stack([calE, shw], 1),
        "targets": lep[:, None],
        "extra": np.stack([(rng.random(n) < 0.3).astype(np.float32), shw], 1),
        "names": {"vector": ["png.calE", "png.len"], "scalar": ["calE", "shwCalE"],
                  "target": ["trueLepE"], "extra": ["passAnaFull", "shwCalE"]},
    }


CFG = {
    "target": ["trueLepE"], "seed": 0, "test_size": 0.2, "valid_size": 0.1,
    "event_selection": {"all": {"shwCalE": [0.0, 2.0]}, "train": {"trueLepE": [0.0, 1e9]}},
}


class EventSelection(unittest.TestCase):
    def setUp(self):
        self.a = synthetic_arrays()
        self.rows = np_reader.split_indices(len(self.a["offsets"]) - 1, CFG)

    def test_no_selection_is_noop(self):
        cfg = {k: v for k, v in CFG.items() if k != "event_selection"}
        out = es.apply_event_selection(self.a, cfg, *self.rows)
        for o, r in zip(out, self.rows):
            self.assertIs(o, r)

    def test_cuts(self):
        tr, va, te = es.apply_event_selection(self.a, CFG, *self.rows)
        shw = self.a["scalars"][:, 1]
        lep = self.a["targets"][:, 0]
        for rows, orig in zip((tr, va, te), self.rows):
            self.assertTrue(np.all((shw[rows] >= 0) & (shw[rows] < 2.0)))
            self.assertTrue(set(rows) <= set(orig))
            # exactly the events of the split that pass (none lost, NaN removed)
            exp = orig[(shw[orig] >= 0) & (shw[orig] < 2.0)]
            if rows is not tr:
                np.testing.assert_array_equal(rows, exp)
        self.assertTrue(np.all(lep[tr] > 0))                 # train: no placeholders
        self.assertTrue(np.any(lep[va] < 0))                 # valid/test keep them
        self.assertTrue(np.any(lep[te] < 0))

    def test_statistics_and_weights_on_selected_rows(self):
        tr, _, _ = es.apply_event_selection(self.a, CFG, *self.rows)
        stat = np_reader.train_statistics(self.a, tr)
        shw = self.a["scalars"][tr, 1].astype(np.float64)
        self.assertAlmostEqual(stat["shwCalE"][0], shw.mean(), places=5)
        w = TargetSpectrumWeights(self.a["targets"][tr, 0], edges_lin=[0.0, 2.0, 0.05], edges_tail=[],
                                  focus_range=[0.1, 1.5], tail_level=1.0, max_weight=20.0)
        self.assertEqual(len(w.edges), 41)
        self.assertTrue(np.all(np.isfinite(w.getweight(self.a["targets"][tr, 0]))))

    def test_extra_column_and_errors(self):
        cfg = dict(CFG, event_selection={"all": {"passAnaFull": [0.5, 2.0]}})
        tr, va, _ = es.apply_event_selection(self.a, cfg, *self.rows)
        self.assertTrue(np.all(self.a["extra"][va, 0] == 1))
        with self.assertRaises(ValueError):          # truth in 'all'
            es.parse_event_selection(dict(CFG, event_selection={"all": {"trueLepE": [0, 1]}}))
        with self.assertRaises(ValueError):          # unknown block
            es.parse_event_selection(dict(CFG, event_selection={"valid": {"calE": [0, 1]}}))
        with self.assertRaises(ValueError):          # lo >= hi
            es.parse_event_selection(dict(CFG, event_selection={"all": {"calE": [2, 1]}}))
        with self.assertRaises(KeyError):            # unknown column
            es.apply_event_selection(self.a, dict(CFG, event_selection={"all": {"nope": [0, 1]}}),
                                     *self.rows)

    def test_inference_warning(self):
        cols = {"shwCalE": np.array([0.5, 1.9, 2.0, 3.0, np.nan])}
        info = es.outside_selection_fraction(cols, CFG)
        self.assertEqual(info["n_outside"], 3)
        self.assertEqual(info["missing"], [])
        self.assertIsNone(es.outside_selection_fraction(cols, {"target": ["trueLepE"]}))
        info = es.outside_selection_fraction({"calE": np.ones(3)}, CFG)
        self.assertEqual(info["missing"], ["shwCalE"])


if __name__ == "__main__":
    unittest.main()

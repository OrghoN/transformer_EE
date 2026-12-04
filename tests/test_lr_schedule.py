"""transformer_ee/train/lr_schedule.py (torch-free; loaded by path).

    python -m unittest tests/test_lr_schedule.py
"""
import importlib.util
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lr_schedule", str(ROOT / "transformer_ee/train/lr_schedule.py"))
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)


class LRSchedule(unittest.TestCase):
    def test_cosine_with_warmup(self):
        s = ls.parse_lr_schedule({"name": "cosine", "warmup_epochs": 1, "min_lr": 1e-6})
        spe, ep, base = 100, 12, 1e-4
        lrs = [ls.lr_at(i, spe, ep, base, s) for i in range(spe * ep)]
        self.assertAlmostEqual(lrs[0], 1e-6)                       # 0.01 * base
        self.assertTrue(all(b >= a for a, b in zip(lrs[:spe], lrs[1:spe])))   # warm-up rises
        self.assertAlmostEqual(lrs[spe], base)                      # peak after warm-up
        self.assertTrue(all(b <= a + 1e-18 for a, b in zip(lrs[spe:], lrs[spe + 1:])))  # then falls
        self.assertAlmostEqual(lrs[-1], 1e-6)                       # ends at min_lr
        mid = spe + (spe * ep - 1 - spe) // 2
        self.assertTrue(math.isclose(lrs[mid], (base + 1e-6) / 2, rel_tol=0.01))

    def test_constant_and_none(self):
        self.assertIsNone(ls.parse_lr_schedule(None))
        s = ls.parse_lr_schedule({"name": "constant"})
        self.assertEqual(ls.lr_at(500, 100, 12, 3e-4, s), 3e-4)

    def test_resume_is_stateless(self):
        s = ls.parse_lr_schedule({"warmup_epochs": 0.5, "min_lr": 0})
        self.assertEqual(ls.lr_at(777, 100, 12, 1e-4, s), ls.lr_at(777, 100, 12, 1e-4, dict(s)))

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            ls.parse_lr_schedule({"name": "step"})


if __name__ == "__main__":
    unittest.main()

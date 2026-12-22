import csv
import unittest

import numpy as np

from .model import ROOT, predict


class MotionTests(unittest.TestCase):
    def test_hold_and_move(self):
        a = np.random.default_rng(2).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        path = np.repeat(np.eye(4)[None], 8, 0)
        k = np.repeat(np.array([[100.0, 0, 64], [0, 100.0, 64], [0, 0, 1]])[None], 8, 0)
        for output in predict(a, path, k):
            np.testing.assert_array_equal(output, a)
        path[:, 0, 3] = np.arange(8) * 0.03
        saved = path.copy()
        frames = np.stack(list(predict(a, path, k)))
        np.testing.assert_array_equal(saved, path)
        np.testing.assert_array_equal(frames[0], a)
        self.assertEqual(frames.shape, (8, 128, 128, 3))
        self.assertFalse(np.array_equal(frames[-1], a))
        path[2, 0, 3] = np.nan
        with self.assertRaises(ValueError):
            list(predict(a, path, k))

    def test_split(self):
        with (ROOT / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (ROOT.parent / "adaptive/scores.csv").open() as f:
            old = list(csv.DictReader(f))
        self.assertEqual(len({r["clip"] for r in rows}), 164)
        self.assertEqual(sum(int(r["development"]) for r in rows), 44)
        for a, b in zip(rows, old, strict=True):
            self.assertEqual(a["clip"], b["clip"])
            self.assertEqual(a["adaptive_ssim"], b["adaptive_ssim"])
            self.assertEqual(len(bytes.fromhex(a["sha256"])), 32)
            self.assertAlmostEqual(
                81 * float(a["motion_ssim"]), 1 + 80 * float(a["motion_future"]), 6
            )
            if b["development"] == "1":
                self.assertEqual(a["development"], "1")

import csv
import unittest

import numpy as np

from .model import ROOT, predict


class AdaptiveTests(unittest.TestCase):
    def test_hold(self):
        a = np.random.default_rng(2).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        path = np.repeat(np.eye(4)[None], 8, 0)
        k = np.repeat(np.array([[100.0, 0, 64], [0, 100.0, 64], [0, 0, 1]])[None], 8, 0)
        for x in predict(a, path, k):
            np.testing.assert_array_equal(x, a)
        path[:, 0, 3] = np.arange(8) * 0.03
        frames = np.stack(list(predict(a, path, k)))
        self.assertEqual(frames.shape, (8, 128, 128, 3))
        self.assertEqual(frames.dtype, np.uint8)
        self.assertFalse(np.array_equal(frames[-1], a))

    def test_split(self):
        with (ROOT / "scores.csv").open() as f:
            scores = list(csv.DictReader(f))
        with (ROOT.parent / "parallax_v2/scores/clips.csv").open() as f:
            old = list(csv.DictReader(f))
        self.assertEqual(len(scores), 164)
        for a, b in zip(scores, old, strict=True):
            self.assertEqual(
                (a["clip"], a["development"], a["v2_ssim"]),
                (b["clip"], b["development"], b["ssim"]),
            )
        outside = [float(r["adaptive_ssim"]) for r in scores if r["development"] == "0"]
        self.assertEqual(len(outside), 152)
        self.assertAlmostEqual(np.mean(outside), 0.6403509, 6)

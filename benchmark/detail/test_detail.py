import csv
import unittest

import numpy as np

from .evaluate import ROOT
from .model import predict


class DetailTest(unittest.TestCase):
    def test_identity(self):
        first = np.random.default_rng(42).integers(
            256, size=(360, 640, 3), dtype=np.uint8
        )
        path = np.tile(np.eye(4), (3, 1, 1))
        k = np.tile([[500, 0, 320], [0, 500, 180], [0, 0, 1]], (3, 1, 1))
        out = list(predict(first, path, k))
        self.assertEqual(len(out), 3)
        for frame in out:
            np.testing.assert_array_equal(first, frame)
        with self.assertRaises(ValueError):
            list(predict(first[:128, :128], path, k))

    def test_scores(self):
        with (ROOT / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["clip"] for r in rows}), 164)
        self.assertEqual(sum(int(r["development"]) for r in rows), 12)
        self.assertAlmostEqual(
            np.mean([float(r["detail_rounded"]) for r in rows]), 0.7353189, 7
        )
        for r in rows:
            self.assertAlmostEqual(
                81 * float(r["detail_ssim"]), 1 + 80 * float(r["detail_future"]), 6
            )

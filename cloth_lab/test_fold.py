"""Compile the native solver and independently measure the mesh after release."""

import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


class TestFold(unittest.TestCase):
    def test_summary(self):
        with (ROOT / "folds.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 100)
        for subset, total in ((rows[::2], 5), (rows[1::2], 50)):
            self.assertEqual(
                len({(r["lift_m"], r["bend"], r["friction"]) for r in subset}), 50
            )
            self.assertEqual(sum(int(r["pass"]) for r in subset), total)
            for r in subset:
                self.assertEqual(
                    bool(int(r["pass"])),
                    max(float(r["hem_rms_m"]), float(r["surface_rms_m"])) <= 0.045
                    and float(r["final_speed_m_s"]) < 0.05,
                )

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "fold"
            subprocess.run(
                ["c++", "-std=c++17", "-O3", str(ROOT / "fold.cpp"), "-o", exe],
                check=True,
            )
            for ratio in (".8", ".98"):
                p = subprocess.run(
                    [exe, ratio, ".155", ".0002", ".55", "1"],
                    capture_output=True,
                    check=True,
                )
                mesh = np.fromstring(p.stdout.decode(), sep=" ").reshape(61, 28, 40, 3)
                self.assertGreaterEqual(mesh[:, :, :, 2].min(), 5)
                self.assertGreater(mesh[18, 0, 0, 2], 145)
                np.testing.assert_equal(mesh[:, -1, 0, 1], 324)
                target = np.column_stack(
                    [np.arange(40) * 12, np.full(40, 324), np.full(40, 16.5)]
                )
                rms = np.sqrt(np.mean(np.sum((mesh[-1, 0] - target) ** 2, axis=1)))
                self.assertAlmostEqual(
                    rms, float(p.stderr.split()[0]) * 1000, delta=0.9
                )
                self.assertEqual(rms < 45, ratio == ".98")

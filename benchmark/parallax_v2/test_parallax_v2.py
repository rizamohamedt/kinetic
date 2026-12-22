"""Regression tests for confidence gates, coordinate order and output contracts."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
import io

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parallax_v2 import corrected_path, predict
from report import summarize


def inputs(wide=False):
    h, w = (360, 640) if wide else (128, 128)
    y, x = np.indices((h, w))
    first = np.stack([x % 256, y % 256, (x + y) % 256], axis=-1).astype("uint8")
    cam = np.tile(np.eye(4), (11, 1, 1))
    k = np.tile(
        np.array([[w * 0.65, 0, w / 2], [0, h * 1.1, h / 2], [0, 0, 1]]),
        (len(cam), 1, 1),
    )
    return first, cam, k


class CameraTests(unittest.TestCase):
    def test_stationary(self):
        for wide in (True, False):
            a, c, k = inputs(wide)
            for n in (1, 2, 11):
                for frame in predict(a, c[:n], k[:n]):
                    np.testing.assert_array_equal(frame, a)

    def test_wide_band(self):
        a, c, k = inputs(True)
        c[:, 0, 3] = np.linspace(0, 0.06, len(c))
        for x in (a, c, k):
            x.setflags(write=False)
        poses = corrected_path(c)
        np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-10)
        result = np.stack(list(predict(a, c, k)))
        self.assertEqual(result.shape, (11, 360, 640, 3))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[0], a)
        self.assertFalse(np.array_equal(result[-1], a))
        self.assertGreater(result[-1, 180, 100, 0], a[180, 100, 0])

    def test_invalid(self):
        a, c, k = inputs()
        for args in [
            (a[:, 1:], c, k),
            (a.astype(float), c, k),
            (a, c, k[:-1]),
            (a, c, k * 0),
            (a, c[:0], k[:0]),
            (a, c * np.nan, k),
        ]:
            with self.assertRaises(ValueError):
                list(predict(*args))

    def test_reductions(self):
        src = HERE / "scores"
        expected = json.loads((src / "summary.json").read_text())
        self.assertEqual(
            hashlib.sha256((HERE / "parallax_v2.py").read_bytes()).hexdigest(),
            expected["renderer_sha256"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for f in ("frames.csv", "outputs.csv"):
                (out / f).write_bytes((src / f).read_bytes())
            with redirect_stdout(io.StringIO()):
                summarize(out)
            for f in ("clips.csv", "summary.json"):
                self.assertEqual((out / f).read_bytes(), (src / f).read_bytes())
            with (out / "clips.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 164)
            self.assertEqual(sum(int(r["development"]) for r in records), 12)


if __name__ == "__main__":
    unittest.main()

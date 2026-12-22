"""Offline checks of geometry, causality, metrics and the released result tables."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest
import cv2
import numpy as np
import benchmark as bench
from projection import landmarks, resize

HERE = Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def test_kinematics(self):
        # Reference landmarks computed with MuJoCo 4.2.0 and the linked MJCF.
        expected = [[148.03465165, -19.53687749, 200.08847970],
                    [277.97766655, -42.44933697, 228.63461919],
                    [303.61308633, -45.13606605, 71.04895068],
                    [285.62951714, 10.30872163, 113.85616001]]
        np.testing.assert_allclose(landmarks([10, 30, -40, 95, 12, 55]), expected,
                                   rtol=0, atol=1e-7)

    def test_action_causality(self):
        # Synthetic shapes with the layout assumed by the method.
        rgb = np.full((600, 800, 3), 180, np.uint8)
        rgb[:350, 225:360] = 0
        rgb[270:310, 100:140] = (0, 0, 175)
        rgb[400:520, 240:365] = (0, 0, 175)
        commands = np.tile([0., 0., 0., 97., 0., 45.], (6, 1))
        a, _ = bench.forecast(rgb, commands)
        commands[3:, 0] = 17.
        b, _ = bench.forecast(rgb, commands)
        for k in ('arm', 'arm_cube'):
            for i in range(6):
                np.testing.assert_array_equal(a[k][i], resize(rgb))
                if i < 3:
                    np.testing.assert_array_equal(a[k][i], b[k][i])
                else:
                    self.assertFalse(np.array_equal(a[k][i], b[k][i]))

    def test_metrics(self):
        def edge_at(x):
            a = np.zeros((12, 12), np.uint8)
            if x is not None:
                a[4, x] = 255
            return a, cv2.dilate(a, np.ones((3, 3), np.uint8)), int(x is not None)
        for x, y, expected in [(1, 2, 1), (1, 3, 0), (1, None, 0), (None, None, 1)]:
            self.assertEqual(bench.edge_f1(edge_at(x), edge_at(y)), expected)
        white = np.full((8, 8, 3), 255, np.uint8)
        self.assertEqual(bench.mse(white, 255 - white), 1.)
        self.assertEqual(bench.mse(white, white), 0.)
        self.assertAlmostEqual(bench.psnr(0.01), 20.)

    def test_archive(self):
        results = HERE / 'results'
        summary = json.loads((results / 'results.json').read_text())
        for name, digest in summary['sha256'].items():
            path = (results if name.endswith('.csv') else HERE) / name
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)
        with (results / 'frames.csv').open() as f:
            csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(csv_rows), summary['scored_frames'])
        self.assertEqual(len(csv_rows), 2046)
        self.assertEqual([e['episode'] for e in summary['episodes']], list(range(6)))
        for e in summary['episodes']:
            rows = [r for r in csv_rows if int(r['episode']) == e['episode']]
            self.assertEqual([int(r['frame']) for r in rows], list(range(1, e['scored'] + 1)))
            for method in bench.METHODS:
                mse = np.mean([float(r[method + '_mse']) for r in rows])
                f1 = np.mean([float(r[method + '_edge_f1']) for r in rows])
                self.assertAlmostEqual(e['scores'][method]['psnr_db'], -10 * np.log10(mse), 9)
                self.assertAlmostEqual(e['scores'][method]['edge_f1'], f1, 9)
        for method in bench.METHODS:
            for k in ('psnr_db', 'edge_f1'):
                v = [e['scores'][method][k] for e in summary['episodes']]
                self.assertAlmostEqual(summary['methods'][method]['macro_' + k], sum(v)/6, 12)
        delayed = json.loads((results / 'delay.json').read_text())
        self.assertEqual(sha256((HERE / 'delay_check.py').read_bytes()).hexdigest(),
                         delayed['sha256_delay_script'])


if __name__ == '__main__':
    unittest.main()

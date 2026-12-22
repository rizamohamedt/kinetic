"""Offline checks of the prediction interface, original pilot and all scored rows."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
import cv2
import numpy as np

import benchmark as b

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'


def example():
    rgb = np.full((600, 800, 3), 180, np.uint8)
    rgb[:350, 225:360] = 0
    rgb[270:310, 100:140] = (0, 0, 175)
    rgb[400:520, 240:365] = (0, 0, 175)
    commands = np.tile([0., 0., 0., 97., 0., 45.], (11, 1))
    return rgb, commands


class Protocol(unittest.TestCase):
    def test_lag_and_causality(self):
        rgb, commands = example()
        fixed, events = b.forecast(rgb, commands)
        self.assertFalse(events['fallback'])
        commands[3:, 0] = 17.
        moved, _ = b.forecast(rgb, commands)
        for i in range(len(commands)):
            np.testing.assert_array_equal(fixed['revised'][i], b.resize(rgb))
            self.assertEqual(np.array_equal(moved['revised'][i], fixed['revised'][i]), i < 6)
        prefix, _ = b.forecast(rgb, commands[:8])
        np.testing.assert_array_equal(prefix['revised'], moved['revised'][:8])

    def test_no_frame_omission(self):
        rgb, commands = example()
        rgb[:] = 180
        fallback, events = b.forecast(rgb, commands)
        self.assertTrue(events['fallback'])
        for method in b.METHODS:
            self.assertEqual(len(fallback[method]), len(commands))
            np.testing.assert_array_equal(fallback[method], fallback['repeat'])

    def test_metric(self):
        def edge(x):
            pixels = np.zeros((12, 12), np.uint8)
            if x is not None:
                pixels[4, x] = 255
            return pixels, cv2.dilate(pixels, b.TOLERANCE), int(x is not None)
        for x, y, expected in [(3, 4, 1), (4, 3, 1), (3, 5, 0), (3, None, 0), (None, None, 1)]:
            self.assertEqual(b.edge_f1(edge(x), edge(y)), expected)
        white = np.full((8, 8, 3), 255, np.uint8)
        self.assertEqual(b.mse(white, 255 - white), 1.)
        self.assertEqual(b.mse(white, white), 0.)
        self.assertAlmostEqual(b.psnr(.01), 20.)


class Scores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((RESULTS / 'results.json').read_text())
        cls.episodes = cls.data['episodes']

    def test_hashes(self):
        for name, digest in self.data['sha256'].items():
            file = (RESULTS if name == 'frames.csv' else HERE) / name
            self.assertEqual(sha256(file.read_bytes()).hexdigest(), digest, name)

    def test_original_six(self):
        original = json.loads((HERE / 'original_six.json').read_text())
        self.assertEqual(original['original_py_sha256'], self.data['sha256']['original.py'])
        for recorded, rerun in zip(original['episodes'], self.episodes[:6], strict=True):
            for k, v in recorded.items():
                if k != 'scores':
                    self.assertEqual(rerun[k], v, k)
            for method, scores in recorded['scores'].items():
                self.assertEqual(rerun['scores'][method], scores, method)

    def test_every_frame(self):
        rows = np.genfromtxt(RESULTS / 'frames.csv', delimiter=',', names=True)
        self.assertEqual([e['episode'] for e in self.episodes], list(range(40)))
        self.assertEqual(len(rows), 12800)
        self.assertEqual(sum(e['scored'] for e in self.episodes[:6]), 2046)
        self.assertEqual(sum(e['scored'] for e in self.episodes[6:]), 10754)
        for e in self.episodes:
            matching = rows[rows['episode'] == e['episode']]
            np.testing.assert_array_equal(matching['frame'], np.arange(1, e['scored'] + 1))
            for method in b.METHODS:
                mse = np.mean(matching[method + '_mse'])
                f1 = np.mean(matching[method + '_edge_f1'])
                self.assertAlmostEqual(e['scores'][method]['psnr_db'], -10 * np.log10(mse), 9)
                self.assertAlmostEqual(e['scores'][method]['edge_f1'], f1, 9)
        for subset, items in [('development', self.episodes[:6]), ('unseen', self.episodes[6:]),
                              ('all', self.episodes)]:
            for method in b.METHODS:
                report = self.data[subset][method]
                for k in ('psnr_db', 'edge_f1'):
                    values = [r['scores'][method][k] for r in items]
                    self.assertAlmostEqual(report['macro_' + k], sum(values) / len(items), 11)


if __name__ == '__main__':
    unittest.main()

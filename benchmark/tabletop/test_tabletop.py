"""Tests with generated images and poses only."""

import unittest

import numpy as np

from tabletop import _occluder_delta, predict


class RendererTests(unittest.TestCase):
    def test_top_component(self):
        image = np.full((128, 128, 3), 180, np.uint8)
        image[:15, 64:80] = (5, 40, 180)
        image[80:95, 64:80] = (5, 40, 180)
        delta = _occluder_delta(image)
        self.assertGreater(delta[5, 70, 0], 100)
        self.assertEqual(float(delta[85, 70, 0]), 0)

    def test_static(self):
        image = np.full((128, 128, 3), 180, np.uint8)
        image[:15, 64:80] = (5, 40, 180)
        cam = np.tile(np.eye(4), (6, 1, 1))
        K = np.tile([[75.0, 0, 64], [0, 133.0, 64], [0, 0, 1]], (6, 1, 1))
        outputs = np.stack(list(predict(image, cam, K)))
        np.testing.assert_array_equal(outputs, np.broadcast_to(image, outputs.shape))

    def test_color_and_input_preservation(self):
        image = np.full((128, 128, 3), (30, 95, 144), np.uint8)
        cam = np.tile(np.eye(4), (7, 1, 1))
        cam[:, 0, 3] = np.linspace(0.0, 0.1, 7)
        K = np.tile([[75.0, 0, 64], [0, 133.0, 64], [0, 0, 1]], (7, 1, 1))
        for x in (image, cam, K):
            x.setflags(write=False)
        outputs = np.stack(list(predict(image, cam, K)))
        self.assertEqual(outputs.shape, (7, 128, 128, 3))
        self.assertEqual(outputs.dtype, np.uint8)
        np.testing.assert_array_equal(outputs, np.broadcast_to(image, outputs.shape))


if __name__ == "__main__":
    unittest.main()

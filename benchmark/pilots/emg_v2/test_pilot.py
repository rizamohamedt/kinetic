"""Small synthetic checks. No downloads."""

import unittest

import numpy as np
from baselines import METHODS, PLANES, predict, render
from evaluate import psnr
from mcap_subset import pose
from workstation import project_grid, revised


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.first = np.zeros((128, 128, 3), np.uint8)
        self.first[40:50, 60:70] = [15, 160, 230]
        self.K = np.array([[50.0, 0.0, 63.5], [0.0, 75.0, 63.5], [0.0, 0.0, 1.0]])

    def test_horizontal_plane_analytic_warp(self):
        # Looking straight down a half-metre above a table, a 5 cm rightward
        # camera translation puts the original center 5 pixels left of center.
        y, x = np.indices((128, 128))
        rays = np.linalg.inv(self.K) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
        grids = list(
            project_grid(
                self.K,
                rays,
                np.array([0.0, 0.0, 1.0]),
                np.array([0.05, 0.0, 0.0]),
                128,
                128,
            )
        )
        np.testing.assert_allclose(grids[3][0], x + 5.0, atol=1e-5)
        np.testing.assert_allclose(grids[3][1], y, atol=1e-5)

    def test_rollout_uses_current_pose_only(self):
        poses = np.stack([np.eye(4)] * 3)
        poses[1, 0, 3] = 0.05
        t = np.array([0, 50_000_000, 200_000_000])
        a = next(revised(self.first, poses, self.K, t))
        b = next(revised(self.first, poses[:2], self.K, t[:2]))
        for old, new in zip(a, b, strict=True):
            np.testing.assert_array_equal(old, new)

    def test_no_motion(self):
        path = np.stack([np.eye(4)] * 3)
        ts = np.array([0, 1_000_000_000, 2_000_000_000])
        outputs = list(predict(self.first, path, self.K, ts))
        self.assertEqual(len(outputs), 2)
        for out in outputs:
            self.assertEqual(tuple(out), METHODS)
            np.testing.assert_array_equal(out["static"], self.first)
            np.testing.assert_array_equal(out["rotation"], out["blur"])
            np.testing.assert_array_equal(out["planes"], out["blur"])

    def test_translation_direction_and_depth(self):
        # A camera moving 5 cm right shifts a 50 cm distant object left by
        # 50 px * 0.05 / 0.5 = 5 px. The infinite-depth layer stays fixed.
        source = self.first.astype(np.float32)
        args = (
            source,
            np.zeros_like(source),
            self.K,
            np.eye(3),
            np.array([0.05, 0.0, 0.0]),
        )
        np.testing.assert_array_equal(
            render(*args, [(2.0, 1)]), np.roll(source, -5, axis=1)
        )
        np.testing.assert_array_equal(render(*args, [(0.0, 1)]), source)
        self.assertEqual(sum(w for _, w in PLANES), 16)

    def test_causality_and_world_frame(self):
        path = np.stack([np.eye(4)] * 3)
        path[1, 0, 3] = 0.05
        path[2, 0, 3] = -0.08
        times = np.array([0, 50_000_000, 200_000_000])
        world = pose([1.0, 2.0, 3.0, 0.0, 0.0, 0.6, 0.8])
        a = next(predict(self.first, path, self.K, times))
        b = next(predict(self.first, (world @ path)[:2], self.K, times[:2]))
        for name in METHODS:
            np.testing.assert_array_equal(a[name], b[name])

    def test_metric(self):
        self.assertEqual(psnr(255**2), 0.0)
        self.assertAlmostEqual(psnr(255**2 / 2), 3.0102999566)
        self.assertTrue(np.isinf(psnr(0.0)))


if __name__ == "__main__":
    unittest.main()

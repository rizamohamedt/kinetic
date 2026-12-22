"""Geometry and observation boundary checks without a real recording."""

import unittest

import numpy as np
from project import predict, scatter
from recording import camera


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[50.0, 0.0, 63.5], [0.0, 75.0, 63.5], [0.0, 0.0, 1.0]])
        self.img = np.zeros((128, 128, 3), np.uint8)
        self.img[50:60, 70:80] = (123, 204, 14)
        self.depth = np.full((128, 128), 0.75)
        self.poses = np.stack([np.eye(4)] * 3)
        self.intrinsics = np.stack([self.K] * 3)
        self.dt = np.array([0.0, 0.25, 0.5])

    def predictions(self):
        return list(predict(self.img, self.depth, self.poses, self.intrinsics, self.dt))

    def test_stationary(self):
        for out in self.predictions():
            np.testing.assert_array_equal(out["static"], self.img)
            for name in ("rotation", "fixed", "median", "lidar"):
                np.testing.assert_array_equal(out[name], out["blur"])

    def test_depth_ablation(self):
        self.poses[1, 0, 3] = 0.05
        a = self.predictions()[0]
        np.testing.assert_array_equal(a["lidar"], a["median"])
        np.testing.assert_array_equal(a["lidar"], a["fixed"])
        self.depth[:] = 0.45
        b = self.predictions()[0]
        for key in ("static", "rotation", "blur", "fixed"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["lidar"], b["lidar"]))

    def test_pose_direction(self):
        np.testing.assert_array_equal(
            camera([0, 0, 0, 1, 0, 0, 0]), np.diag([1, -1, -1, 1])
        )
        # A 5 cm rightward camera displacement shifts points 50 cm away
        # by 50 px * 0.05/0.5 = 5 px to the left.
        y, x = np.indices((128, 128))
        rays = np.linalg.inv(self.K) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
        points = 0.5 * rays - np.array([[0.05], [0.0], [0.0]])
        shifted = scatter(
            self.img.reshape(-1, 3), points, self.K, np.zeros_like(self.img), 0.01
        )
        np.testing.assert_allclose(shifted, np.roll(self.img, -5, axis=1), atol=1e-4)

    def test_no_later_motion_dependency(self):
        a = self.predictions()[0]
        self.poses[2, 2, 3] = 1.3
        self.intrinsics[2, 0, 0] = 200.0
        b = self.predictions()[0]
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


if __name__ == "__main__":
    unittest.main()

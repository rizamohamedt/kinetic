"""Analytic test cases with no MemoBench inputs."""

import unittest

import numpy as np

from real3 import corrected_path, predict


def scene():
    poses = np.tile(np.eye(4), (81, 1, 1))
    intr = np.tile([[75.0, 0.0, 64.0], [0.0, 133.0, 64.0], [0.0, 0.0, 1.0]], (81, 1, 1))
    image = np.broadcast_to(
        np.arange(128, dtype=np.uint8)[None, :, None], (128, 128, 3)
    ).copy()
    return image, poses, intr


def turn(poses):
    angle = np.r_[np.zeros(9), np.linspace(0.0, 0.7, len(poses) - 9)]
    c, s = np.cos(angle), np.sin(angle)
    poses[:, 0, 0] = poses[:, 2, 2] = c
    poses[:, 0, 2] = s
    poses[:, 2, 0] = -s
    poses[:, 0, 3] = 0.32 * s
    poses[:, 2, 3] = 0.32 * (c - 1)


class CameraTests(unittest.TestCase):
    def test_stationary(self):
        image, poses, intr = scene()
        frames = np.stack(list(predict(image, poses, intr)))
        self.assertEqual(frames.shape, (81, 128, 128, 3))
        self.assertEqual(frames.dtype, np.uint8)
        np.testing.assert_array_equal(frames, np.broadcast_to(image, frames.shape))

    def test_geometry(self):
        image, poses, intr = scene()
        turn(poses)
        for array in (image, poses, intr):
            array.setflags(write=False)
        fixed = corrected_path(poses)
        self.assertEqual(fixed.dtype, np.float64)
        self.assertFalse(np.shares_memory(fixed, poses))
        rotations = fixed[:, :3, :3]
        np.testing.assert_allclose(np.linalg.det(rotations), 1.0, atol=1e-10)
        np.testing.assert_allclose(
            rotations @ rotations.transpose(0, 2, 1),
            np.broadcast_to(np.eye(3), rotations.shape),
            atol=1.0e-10,
        )
        self.assertGreater(fixed[-1, 0, 3], 0.0)
        self.assertLess(fixed[-1, 2, 3], 0.0)
        frames = np.stack(list(predict(image, poses, intr)))
        np.testing.assert_array_equal(frames[0], image)
        self.assertGreater(frames[20, 64, 64, 0], image[64, 64, 0])

    def test_uniform_and_short(self):
        image, poses, intr = scene()
        turn(poses)
        flat = np.full_like(image, [19, 121, 225])
        for n in (1, 2, 3, 81):
            out = np.stack(list(predict(flat, poses[:n], intr[:n])))
            np.testing.assert_array_equal(out, np.broadcast_to(flat, out.shape))

    def test_origin_reset(self):
        image, poses, intr = scene()
        poses[1:, 0, 3] = 0.007
        poses[1:, 2, 3] = -0.11
        smoothed = corrected_path(poses)
        self.assertLess(np.linalg.norm(smoothed[-1, :3, 3] - smoothed[0, :3, 3]), 0.001)
        np.testing.assert_array_equal(next(predict(image, poses, intr)), image)


if __name__ == "__main__":
    unittest.main()

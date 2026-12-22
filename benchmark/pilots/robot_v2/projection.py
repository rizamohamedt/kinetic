"""Causal image forecast from one initial view and a stream of SO-101 commands."""
from collections import deque
import cv2
import numpy as np

from original import Camera, Forecaster as Original, HEIGHT, WIDTH, N, U, V
from original import landmarks, over, resize

# A heuristic alternative to the dataset's stated degrees. Approximate half
# travel of each SO-101 joint, divided by 100. The grip trigger stays unchanged.
JOINT_SCALE = np.array([1.1, 1., .96, .95, 1.6, 1.])


class Forecaster(Original):
    """Scene-specific kinematics with lag and spatial uncertainty."""
    def __init__(self, rgb):
        super().__init__(rgb)
        self.history = deque(maxlen=4)
        # The external camera is fixed. The stationary dark mount is often
        # occluded in frame zero. Use an approximate footprint for this view.
        src = resize(rgb, N).astype(np.float32)
        table = np.median(src[150:240, 145:215], axis=(0, 1))
        clean = src + (table - src) * self.arm[..., 3:]
        base = ((np.abs((U - 340.) / 55)**3 +
                 np.abs((V - 45.) / 64)**3) < 1).astype(np.float32)
        base = cv2.GaussianBlur(base, (0, 0), 3.)[..., None]
        self.background = (clean * (1 - .85 * base) + 24 * .85 * base).astype(np.float32)
        self.empty = (self.background +
                      (table - self.background) * self.cube[..., 3:]).astype(np.float32)

    def step(self, previous_action):
        """Forecast t using at most the command prefix ending at t-1."""
        self.history.append(np.asarray(previous_action).copy())
        # Approximate 100 ms transport delay. Hold command zero at startup.
        target = self.history[0] * JOINT_SCALE
        if self.command is None:
            self.command = target.copy()
            xyz = landmarks(self.command)
            self.camera = Camera(xyz[1], self.anchor)
            self.start = self.camera.project(xyz)
        else:
            self.command += .42 * (target - self.command)
        xyz = landmarks(self.command)
        delta = self.camera.project(xyz) - self.start
        arm, mix = self.warp_arm(self.start + delta)
        # Average over a triangular translation distribution whose support
        # grows with projected motion. Preserve a sharp component near edges.
        distance = np.linalg.norm(delta, axis=1).max()
        radius = round(.9 * min(8., .8 + .047 * distance))
        kernel = (2 * radius + 1,) * 2
        uncertain = cv2.blur(cv2.blur(arm, kernel), kernel)
        arm = cv2.addWeighted(uncertain, .55, arm, .45, 0.)
        self.move_cube(xyz[2])
        bg = self.background
        if np.any(self.shift):
            tx, ty = self.shift * N / np.array([WIDTH, HEIGHT])
            transform = np.array([[1., 0., tx], [0., 1., ty]])
            carried = cv2.warpAffine(self.cube, transform, (N, N))
            carried = cv2.GaussianBlur(carried, (0, 0), 3.)
            bg = over(carried, self.empty)
        # Soft local darkening approximates a cast shadow on the table.
        shadow = cv2.blur(cv2.blur(arm[..., 3], (37, 37)), (25, 25))
        bg = bg * (1 - .2 * shadow[..., None])
        prediction = resize(over(arm, bg))
        out = self.first + .96 * mix * (prediction - self.first)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

"""Analytic tabletop reprojection using gravity-aligned odometry.

The model has a fixed scene prior and uses a single RGB input. The y direction
of the odometry world is treated as down. This assumption will be wrong for
trajectories expressed in an unrelated coordinate frame.
"""

import cv2
import numpy as np
from baselines import METHODS as CONTROLS
from baselines import predict as controls

METHODS = (*CONTROLS, "table", "workstation")


def quantize(rgb):
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


def project_grid(K, rays, normal, t, h, w):
    """Return the inverse sampling grid for each hypothesized plane height.

    Camera rays are in the initial optical coordinates. A target ray X=t+s*r
    intersects n.X=d at s=(d-n.t)/(n.r). Projecting the equivalent homogeneous
    point (d-n.t)*r+(n.r)*t avoids dividing by a vanishing n.r near the horizon.
    Above the horizon and beyond the plane, use distant-scene rotation.
    """
    turn = K @ rays
    slope = np.maximum(normal @ rays, 0.0)
    parallax = np.outer(K @ t, slope)
    for height in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        clearance = height - normal @ t
        p = clearance * turn + parallax if clearance > 0 else turn
        uv = (p[:2] / np.maximum(p[2], 1e-6)).astype(np.float32)
        uv[:, p[2] <= 0] = -1e3
        yield uv.reshape(2, h, w)


def revised(first, poses, K, timestamps):
    """Yield the simple table control and the full workstation prediction."""
    h, w = first.shape[:2]
    image = first.astype(np.float32)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x, y = (u + 0.5) / w, (v + 0.5) / h
    # Fixed, broad activity prior for the lower middle of an egocentric view.
    active = np.exp(-(((x - 0.5) / 0.35) ** 2 + ((y - 0.78) / 0.32) ** 2)).astype(
        np.float32
    )
    start = poses[0, :3, :3].T
    normal = start[:, 1]
    rays = np.linalg.inv(K) @ np.stack((u.ravel(), v.ravel(), np.ones(h * w)))
    prior = cv2.GaussianBlur(image, (0, 0), 12.0)
    mean = image.mean()
    plain_fill = 0.5 * cv2.GaussianBlur(image, (0, 0), 16.0) + 0.5 * image.mean(
        axis=(0, 1)
    )

    # Desktop 50 cm below the camera, raised foreground 10 cm above it.
    # Both distributions use binomial weights with 10 cm standard deviation.
    mass = np.array([1, 4, 6, 4, 1], np.float32)[:, None, None] / 16.0
    weights = np.zeros((6, h, w), np.float32)
    weights[:-1] += mass * active
    weights[1:] += mass * (1 - active)
    for j in range(1, len(poses)):
        dt = (timestamps[j] - timestamps[0]) * 1e-9
        R = start @ poses[j, :3, :3]
        t = start @ (poses[j, :3, 3] - poses[0, :3, 3])
        # A chordal measure of rotation and elapsed time model alignment error.
        turn = np.linalg.norm(R - np.eye(3)) / np.sqrt(2)
        sigma = np.sqrt(0.04 + 0.25 * dt + 2 * turn**2)
        src = cv2.GaussianBlur(image, (0, 0), sigma)
        plain_src = cv2.GaussianBlur(image, (0, 0), np.sqrt(dt))
        acc, plain = np.zeros_like(src), np.zeros_like(src)
        support, plain_support = np.zeros((2, h, w, 1), np.float32)
        for k, (ux, vy) in enumerate(project_grid(K, R @ rays, normal, t, h, w)):
            # A one-pixel transition at the edge of observed support.
            edge = np.maximum.reduce([-ux, -vy, ux - w + 1, vy - h + 1])
            support_k = np.clip(1 - edge, 0, 1)[:, :, None]
            a = weights[k, :, :, None] * support_k
            acc += a * cv2.remap(
                src, ux, vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            support += a
            if k > 0:
                b = mass[k - 1] * support_k
                plain += b * cv2.remap(
                    plain_src, ux, vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                plain_support += b
            if k == 3:  # 50 cm table
                extend = cv2.remap(
                    prior, ux, vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
        plain += (1.0 - plain_support) * plain_fill
        pred = acc + (1.0 - support) * (0.6 * extend + 0.2 * prior + 0.2 * mean)

        # Dynamic objects can move independently. Diffuse predicted colors
        # in the work area. Near the bottom allow a wearer-relative layer.
        change = 1.0 - np.exp(-dt)
        soft = cv2.GaussianBlur(pred, (0, 0), 12.0)
        pred += (soft - pred) * (change * (0.10 + 0.6 * active))[:, :, None]
        pred = pred + (0.25 * (y**4) * change)[:, :, None] * (prior - pred)

        # Approximate partial exposure compensation using input luminance
        # and predicted brightness only.
        gain = np.sqrt((mean + 10) / (pred.mean() + 10))
        yield quantize(plain), quantize(pred * gain)


def predict(first, poses, K, timestamps):
    """Original controls are imported without modification."""
    old = controls(first, poses, K, timestamps)
    new = revised(first, poses, K, timestamps)
    for pred, (table, workstation) in zip(old, new, strict=True):
        yield {**pred, "table": table, "workstation": workstation}

"""Fixed camera-conditioned RGB baselines. No training, depth or target images."""

import cv2
import numpy as np

# Binomial quadrature over inverse depths (m^-1). The central plane is at
# 50 cm, a hand's reach below the head camera. Zero denotes pure rotation.
PLANES = [(0.0, 1), (1.0, 4), (2.0, 6), (3.0, 4), (4.0, 1)]
METHODS = ("static", "blur", "rotation", "planes")


def render(source, fill, K, rotation, translation, planes):
    """Target-to-source inverse warp averaged across frontoparallel planes."""
    h, w = source.shape[:2]
    rays = rotation @ np.linalg.inv(K)
    y, x = np.ogrid[:h, :w]
    forward = rays[2, 0] * x + rays[2, 1] * y + rays[2, 2] > 0
    rgba = np.dstack((source, np.ones((h, w), np.float32)))
    out = np.zeros_like(rgba)
    for rho, weight in planes:
        scale = 1.0 - rho * translation[2]
        if scale <= 0:
            continue
        # In source coordinates a sampled target ray is X = t + s*ray.
        # Its intersection with the plane at source Z = 1/rho projects
        # under K ((1-rho*t_z)I + rho*t*e_z^T) R K^-1.
        matrix = np.eye(3) * scale
        matrix[:, 2] += rho * translation
        H = K @ matrix @ rays
        out += weight * cv2.warpPerspective(
            rgba,
            H,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
        )
    out[~forward] = 0
    out /= sum(a for _, a in planes)
    return out[:, :, :3] + (1.0 - out[:, :, 3:4]) * fill


def predict(first, poses, K, timestamps):
    """Predict all frames after frame zero, without subsequent image input.

    poses[j] maps optical coordinates at j into the odometry world.
    timestamps are integer nanoseconds. Inputs are square RGB at 128 x 128.
    """

    def uint8(x):
        return np.rint(np.clip(x, 0.0, 255.0)).astype(np.uint8)

    initial = first.astype(np.float32)
    # Unknown image regions revert to low-frequency input color.
    prior = cv2.GaussianBlur(initial, (0, 0), 16.0)
    fill = 0.5 * prior + 0.5 * initial.mean(axis=(0, 1))
    R0 = poses[0, :3, :3].T
    for j in range(1, len(poses)):
        dt = (timestamps[j] - timestamps[0]) * 1e-9
        # Simple diffusion with 2 px standard deviation after 1 s.
        smooth = cv2.GaussianBlur(initial, (0, 0), 2.0 * np.sqrt(dt))
        R = R0 @ poses[j, :3, :3]
        t = R0 @ (poses[j, :3, 3] - poses[0, :3, 3])
        yield {
            "static": first,
            "blur": uint8(smooth),
            "rotation": uint8(render(smooth, fill, K, R, t, [(0.0, 1)])),
            "planes": uint8(render(smooth, fill, K, R, t, PLANES)),
        }

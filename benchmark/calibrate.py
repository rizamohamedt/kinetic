"""Camera-path denoising for single-image reprojection on handheld videos.

This is a separate real-camera model. It assumes a short pause at recording
start and uncertain forward translation. It uses only the prescribed camera
trajectory to correct the poses, and only the input still to infer colors.
"""

import numpy as np

if __package__:
    from . import parallax
else:
    import parallax


def corrected_path(cam):
    """Return corrected camera-to-world poses, preserving the input array.

    The input is assumed to be a sequence of 4x4 matrices, approximately in
    metres with initial axes approximately world-aligned. The whole *camera*
    path is available before prediction. No subsequent RGB frames are used.
    """
    path = np.array(cam, dtype=np.float64, copy=True)
    if len(path) < 2:
        return path

    # A reset at initialization can bias frame zero relative to the remaining
    # record. Use the median of five adjacent poses after that reset as a
    # second estimate of the origin. Trust the reported one more for a fast
    # initial rotation (>0.1 rad) or lateral displacement (>5 cm).
    prefix = path[1:6]
    loc = np.median(prefix[:, :3, 3], axis=0)
    rot = np.median(prefix[:, :3, :3], axis=0)
    angle = np.linalg.norm(rot - path[0, :3, :3]) / np.sqrt(2)
    motion = np.linalg.norm(loc[:2] - path[0, :2, 3])
    weight = 1.0 / (1 + (angle / 0.1) ** 4 + (motion / 0.05) ** 4)
    path[0, :3, 3] += weight * (loc - path[0, :3, 3])
    rot = path[0, :3, :3] + weight * (rot - path[0, :3, :3])
    u, _, v = np.linalg.svd(rot)
    path[0, :3, :3] = u @ v

    # Smoothly suppress jitter close to the estimated origin. At 128 pixels
    # one half-degree is ~1 pixel of rotational motion. Forward translation
    # is less observable than sideways motion and has a broader deadband.
    R = path[:, :3, :3] - path[:1, :3, :3]
    d = path[:, :3, 3] - path[:1, :3, 3]
    ang = np.linalg.norm(R, axis=(1, 2)) / np.sqrt(2)
    lateral = np.linalg.norm(d[:, :2], axis=1)
    strength = (
        (ang / np.deg2rad(0.5)) ** 2 + (lateral / 0.02) ** 2 + (d[:, 2] / 0.08) ** 2
    )
    gain = strength / (1 + strength)
    path[:, :3, :3] -= (1.0 - gain)[:, None, None] * R
    # Re-orthogonalize the interpolated rotations.
    u, _, v = np.linalg.svd(path[:, :3, :3])
    path[:, :3, :3] = u @ v
    path[:, :3, 3] -= (1.0 - gain)[:, None] * d

    # Allow further scale uncertainty in the forward component near rest.
    path[:, 2, 3] -= (0.75 / (1 + (ang / np.deg2rad(5)) ** 2)) * gain * d[:, 2]
    return path


def predict(start, cam, K):
    """Yield BGR uint8 frames using the original five-plane scene prior."""
    return parallax.predict(start, corrected_path(cam), K)

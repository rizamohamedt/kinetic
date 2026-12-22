"""Predict per-frame affine corrections from the camera trajectory alone."""

from pathlib import Path

import cv2
import numpy as np

from benchmark.parallax_motion.model import predict as motion
from benchmark.parallax_v2.parallax_v2 import corrected_path

ROOT = Path(__file__).resolve().parent


def features(raw, a, j):
    """Describe relative poses, tracking jitter and motion around both endpoints.
    The constants express angles and translations at a nominal square camera scale.
    """
    c = corrected_path(raw)

    def rel(c):
        r = c[a, :3, :3].transpose(0, 2, 1) @ c[j, :3, :3]
        t = np.einsum("ij,ijk->ik", c[j, :3, 3] - c[a, :3, 3], c[a, :3, :3])
        return np.column_stack((r[:, :2, 2], t, r[:, 1, 0])) * [
            75,
            134,
            75,
            134,
            64,
            64,
        ]

    x = rel(c)
    y = rel(raw)

    u = raw[0, :3, :3].T @ raw[:, :3, :3]
    d = (raw[:, :3, 3] - raw[0, :3, 3]) @ raw[0, :3, :3]
    p = np.column_stack((u[:, :2, 2], d, u[:, 1, 0])) * [75, 134, 75, 134, 64, 64]

    def diff(s):
        return (p[np.minimum(s + 1, len(c) - 1)] - p[np.maximum(s - 1, 0)]) / 2

    smooth = cv2.GaussianBlur(p, (1, 0), 1.2)

    def augment(v):
        return np.column_stack((v, v[:, :2] + v[:, 2:4]))

    extra = np.column_stack(
        (
            np.maximum.accumulate(np.linalg.norm(p[:, :2] + p[:, 2:4], axis=1))[j],
            np.linalg.norm(x[:, :2] + x[:, 2:4], axis=1),
            np.linalg.norm(x[:, 2:4], axis=1),
            np.linalg.norm(x[:, :2], axis=1),
            a == 0,
        )
    )
    sign = [-1, 1, -1, 1, 1, -1, -1, 1]
    v = np.column_stack(
        [
            augment(v)
            for v in [
                x,
                x - y,
                y,
                diff(j),
                diff(a),
                p[j] - smooth[j],
                p[a] - smooth[a],
                p[j],
                p[a],
                p[np.minimum(a + 2, len(c) - 1)] - p[a],
                p[np.maximum(0, j - 2)] - p[j],
            ]
        ]
        + [extra]
    )
    return np.arcsinh(v / 2).astype(np.float32), np.array(
        sign * 11 + [1] * 5, np.float32
    )


def correct(cam, k, weights, mix=1.0):
    # Average three stages of nonlinear regression over the two horizontal orientations.
    x, s = features(cam, np.zeros(len(cam), int), np.arange(len(cam)))
    n = len(x)
    u = np.concatenate([x, x * s])
    for l in range(0, 6, 2):
        u = u @ weights[str(l)].transpose(0, 2, 1) + weights[str(l + 1)][:, None, :]
        if l < 4:
            u = u / (1 + np.exp(-np.clip(u, -30, 30)))
    y = (u[:, :n] + u[:, n:] * np.array([-1, 1, 1, -1, -1, 1])).mean(0) * 0.5
    c = corrected_path(cam)
    r = c[0, :3, :3].T @ c[:, :3, :3]
    t = (c[:, :3, 3] - c[0, :3, 3]) @ c[0, :3, :3]
    a = np.linalg.norm((r[:, :2, 2] + 0.8 * t[:, :2]) * [75, 134], axis=1)
    # Suppress corrections at rest and outside the fitted overlap region.
    wt = (a * a / (a * a + 0.7**2)) / (1 + (a / 34) ** 6)
    # The label generator rejects pairs beyond these limits. Use the
    # unmodified intrinsics there, including at the projection horizon.
    outside = (a > 42) | (r[:, 2, 2] < 0.75)
    wt[outside] = 0
    y *= wt[:, None] * mix
    # Compose a centered inverse sampling transform with each intrinsic matrix.
    h = np.tile(np.eye(3), (n, 1, 1))
    h[:, :2, :2] += np.clip(y[:, 2:].reshape(-1, 2, 2) / 38, -0.06, 0.06)
    h[:, :2, 2] = np.clip(y[:, :2], -6, 6) + 63.5 - h[:, :2, :2] @ [63.5, 63.5]
    h[0] = np.eye(3)
    intr = k.astype(np.float64, copy=True)
    intr[:, :2, 2] -= 0.5
    out = np.linalg.inv(h) @ intr
    out[:, :2, 2] += 0.5
    out[outside] = k[outside]
    return out


def predict(start, cam, K):
    if start.shape != (128, 128, 3) or start.dtype != np.uint8:
        raise ValueError("Expected one 128 × 128 uint8 BGR image")
    if not len(cam) or cam.shape != (len(cam), 4, 4) or K.shape != (len(cam), 3, 3):
        raise ValueError("Expected one camera pose and intrinsics per frame")
    if (
        not np.isfinite(cam).all()
        or not np.isfinite(K).all()
        or np.any(K[:, (0, 1), (0, 1)] <= 0)
        or np.any(np.linalg.det(K) == 0)
    ):
        raise ValueError("Invalid camera parameters")
    with np.load(ROOT / "align.npz", allow_pickle=False) as weights:
        intr = correct(cam, K, weights)
    yield from motion(start, cam, intr)

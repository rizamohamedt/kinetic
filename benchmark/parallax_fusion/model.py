"""Parallax Fusion. Only the first image and camera track enter prediction."""

from pathlib import Path

import numpy as np

from benchmark.parallax_align.model import corrected_path, features
from benchmark.parallax_motion.model import predict as motion

from .layers import layers

ROOT = Path(__file__).resolve().parent


def reg(cam, net, flip):
    x, s = features(cam, np.zeros(len(cam), int), np.arange(len(cam)))
    d = net["0"].shape[1]
    v = np.array([1.0, -1, 1, -1, 1, -1, 1, -1] * 11 + [1] * 5, np.float32)
    u = np.stack([x, x * s, x * v, x * v * s])[: (4 if flip else 2), :, :d]
    for l in range(0, 6, 2):
        u = u @ net[str(l)].T + net[str(l + 1)]
        if l < 4:
            u = u / (1 + np.exp(-np.clip(u, -30, 30)))
    h = np.array([-1, 1, 1, -1, -1, 1])
    b = np.array([1, -1, 1, -1, -1, 1])
    y = (u[0] + u[1] * h) * 0.5
    if flip:
        y = 0.5 * y + 0.25 * b * (u[2] + u[3] * h)
    return y


def compose(cam, k, y, mix=0.9, g=0.45):
    c = corrected_path(cam)
    r = c[0, :3, :3].T @ c[:, :3, :3]
    t = (c[:, :3, 3] - c[0, :3, 3]) @ c[0, :3, :3]
    a = np.linalg.norm((r[:, :2, 2] + 0.8 * t[:, :2]) * [75, 134], axis=1)
    wt = (a * a / (a * a + g**2)) / (1 + (a / 42) ** 6)
    outside = (a > 42) | (r[:, 2, 2] < 0.75)
    wt[outside] = 0
    y = y * wt[:, None] * mix
    h = np.tile(np.eye(3), (len(cam), 1, 1))
    h[:, :2, :2] += np.clip(y[:, 2:].reshape(-1, 2, 2) / 38, -0.06, 0.06)
    h[:, :2, 2] = np.clip(y[:, :2], -6, 6) + 63.5 - h[:, :2, :2] @ [63.5, 63.5]
    h[0] = np.eye(3)
    intr = k.astype(np.float64, copy=True)
    intr[:, :2, 2] -= 0.5
    out = np.linalg.inv(h) @ intr
    out[:, :2, 2] += 0.5
    out[outside] = k[outside]
    return out


def correct(cam, K, weights):
    families = []
    for m in range(4):
        nets = [{str(l): weights[f"m{m}_{l}"][i] for l in range(6)} for i in range(4)]
        families.append(np.mean([reg(cam, net, m < 2) for net in nets], axis=0))
    y = np.einsum("i,ijk->jk", [0.35, 0.35, 0.2, 0.1], families)
    return compose(cam, K, y, 0.9, 0.3)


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

    with np.load(ROOT / "camera.npz") as weights:
        intr = correct(cam, K, dict(weights))
    with np.load(ROOT / "post.npz") as weights:
        w, b, out, c = [weights[k] for k in ("w", "b", "out", "c")]
    for frame, x, res in layers(start, cam, intr, motion(start, cam, intr)):
        if x is None:
            yield frame
            continue
        gain = np.tanh(np.maximum(x @ w + b, 0) @ out + c)
        change = (res * gain[:, :, None, :]).sum(-1)
        yield np.rint(frame + 255 * 0.77 * change).clip(0, 255).astype(np.uint8)

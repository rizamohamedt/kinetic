"""Trajectory-conditioned projective corrections and depth-dependent detail."""

from pathlib import Path

import numpy as np

from benchmark.parallax_fusion.model import ROOT as FUSION
from benchmark.parallax_fusion.model import corrected_path, layers, motion
from benchmark.parallax_fusion.model import reg as affine

from .planes import planes
from .temporal import adaptive, context

ROOT = Path(__file__).resolve().parent


def reg(cam, net, scale):
    x, s = (adaptive if scale else context)(
        cam, np.zeros(len(cam), int), np.arange(len(cam))
    )
    d = net["0"].shape[1]
    v = np.array(
        [1.0, -1, 1, -1, 1, -1, 1, -1] * 7 + [1] * 12
        if scale
        else [1.0, -1, 1, -1, 1, -1, 1, -1] * 14,
        np.float32,
    )
    u = np.stack([x, x * s, x * v, x * v * s])[:, :, :d]
    for l in range(0, 6, 2):
        u = u @ net[str(l)].T + net[str(l + 1)]
        if l < 4:
            u = u / (1 + np.exp(-np.clip(u, -30, 30)))
    h = np.array([-1, 1, 1, -1, -1, 1, -1, 1])[: u.shape[-1]]
    b = np.array([1, -1, 1, -1, -1, 1, 1, -1])[: u.shape[-1]]
    y = (u[0] + u[1] * h) * 0.5
    y = 0.5 * y + 0.25 * b * (u[2] + u[3] * h)
    return y


def project(cam, K, z, q):
    c = corrected_path(cam)
    r = c[0, :3, :3].T @ c[:, :3, :3]
    offset = (c[:, :3, 3] - c[0, :3, 3]) @ c[0, :3, :3]
    a = np.linalg.norm((r[:, :2, 2] + 0.8 * offset[:, :2]) * [75, 134], axis=1)
    outside = (a > 42) | (r[:, 2, 2] < 0.75)
    gain = (a * a / (a * a + 0.2**2)) / (1 + (a / 70) ** 6)
    gain[outside] = 0
    y = z * gain[:, None]
    H = np.tile(np.eye(3), (len(cam), 1, 1))
    H[:, :2, :2] += np.clip(y[:, 2:].reshape(-1, 2, 2) / 38, -0.06, 0.06)
    H[:, :2, 2] = np.clip(y[:, :2], -6, 6) + 63.5 - H[:, :2, :2] @ [63.5, 63.5]
    d = np.clip(q * gain[:, None], -1.5, 1.5) / 38**2
    H[:, 2, :2] = -d
    H[:, 2, 2] += d.sum(1) * 63.5
    H[:, :2, :2] -= 63.5 * d[:, None, :]
    H[:, :2, 2] += 63.5**2 * d.sum(1)[:, None]
    H[0] = np.eye(3)
    intr = K.astype(np.float64, copy=True)
    intr[:, :2, 2] -= 0.5
    out = np.linalg.inv(H) @ intr
    out[:, :2, 2] += 0.5
    out[outside] = K[outside]
    return out


def blend(stream, w, strength):
    for frame, x, res in stream:
        if x is None:
            yield frame
            continue
        gain = np.tanh(np.maximum(x @ w["w"] + w["b"], 0) @ w["out"] + w["c"])
        change = (res * gain[:, :, None, :]).sum(-1)
        yield np.rint(frame + 255 * strength * change).clip(0, 255).astype(np.uint8)


def correct(cam, K, weights):
    families = []
    with np.load(FUSION / "camera.npz") as w:
        base = dict(w)
    for m in range(4):
        nets = [{str(l): base[f"m{m}_{l}"][i] for l in range(6)} for i in range(4)]
        families.append(np.mean([affine(cam, net, m < 2) for net in nets], axis=0))
    y = np.einsum("i,ijk->jk", [0.35, 0.35, 0.2, 0.1], families)
    estimates = []
    for m in range(4):
        nets = [
            {str(l): weights[f"m{m}_{l}"][i] for l in range(6)}
            for i in range(len(weights[f"m{m}_0"]))
        ]
        estimates.append(np.mean([reg(cam, net, m == 3) for net in nets], axis=0))
    u, v, q, w = estimates
    shift = 0.6 * (0.5 * y + 0.25 * (u + v)) + 0.4 * w[:, :6]
    perspective = 0.6 * q[:, 6:] + 0.4 * w[:, 6:]
    return project(cam, K, shift, perspective)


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

    with np.load(ROOT / "pulse.npz") as weights:
        intr = correct(cam, K, dict(weights))
    with np.load(FUSION / "post.npz") as w:
        post = dict(w)
    with np.load(ROOT / "detail.npz") as w:
        detail = dict(w)
    stream = blend(layers(start, cam, intr, motion(start, cam, intr)), post, 0.77)
    yield from blend(planes(start, cam, intr, range(len(cam)), stream), detail, 0.35)

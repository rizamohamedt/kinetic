"""Parallax Motion for 128 pixel square inputs."""

from pathlib import Path

import numpy as np

from benchmark.parallax_v2.parallax_v2 import (
    _blur,
    _coarse,
    corrected_path,
)

ROOT = Path(__file__).resolve().parent


def bands(start, cam, K):
    path = corrected_path(cam)
    base = path[0, :3, :3]
    rot = base.T @ path[:, :3, :3]
    t = (path[:, :3, 3] - path[0, :3, 3]) @ base
    f = K[0, (0, 1), (0, 1)]
    motion = (rot[:, :2, 2] + t[:, :2]) * f
    speed = np.linalg.norm(np.diff(motion, axis=0, prepend=motion[:1]), axis=1)
    mag = np.linalg.norm(motion, axis=1)
    turn = np.linalg.norm(rot - np.eye(3), axis=(1, 2))
    shift = np.linalg.norm(t, axis=1)
    back = np.maximum.accumulate(mag) - mag
    y, x = np.indices((128, 128), dtype=np.float32)
    center = np.exp(-(((x - 64) / 30) ** 2) - ((y - 68) / 53) ** 4)
    original = _coarse(start, path, K)
    # A second warp discounts translation in uncertain monocular paths.
    # Rotation and the supplied pixel intrinsics are unchanged.
    damped = path.copy()
    damped[:, :3, 3] = path[0, :3, 3] + 0.55 * (path[:, :3, 3] - path[0, :3, 3])
    enhanced = _coarse(start, damped, K)
    for i, (frame, second) in enumerate(zip(original, enhanced, strict=True)):
        if not i or (turn[i] < 1e-7 and shift[i] < 1e-7 and np.array_equal(K[0], K[i])):
            yield frame, None, None
            continue
        raw = frame.astype(np.float32) / 255
        high = second.astype(np.float32) / 255
        mid = _blur(raw, 1.4)
        low = _blur(raw, 4.0)
        # A small set of residuals. Each is a correction to the original view.
        details = np.stack(
            [
                raw - mid,
                mid - low,
                low - _blur(raw, 10.0),
                high - raw,
                _blur(high - raw, 2.0),
            ],
            -1,
        )
        contrast = _blur(np.abs(details.mean(2)), 2.0)
        features = np.empty((128, 128, 11), np.float32)
        features[:, :, :5] = np.log1p(contrast * 60)
        features[:, :, 5] = center
        features[:, :, 6:] = np.log1p(
            [mag[i], speed[i], turn[i] * 10, shift[i] * 100, back[i] * 0.1]
        )
        yield frame, features, details


def predict(start, cam, K):
    if start.shape != (128, 128, 3) or start.dtype != np.uint8:
        raise ValueError("Expected 128 × 128 BGR uint8 input")
    if cam.shape != (len(cam), 4, 4) or not len(cam) or K.shape != (len(cam), 3, 3):
        raise ValueError("Supply one pose and intrinsics per frame")
    if (
        not np.isfinite(cam).all()
        or not np.isfinite(K).all()
        or np.any(K[:, (0, 1), (0, 1)] <= 0)
    ):
        raise ValueError("Invalid camera input")
    with np.load(ROOT / "motion.npz", allow_pickle=False) as data:
        w, b, out, c = [data[key] for key in ("w", "b", "out", "c")]
    for frame, f, d in bands(start, cam, K):
        if f is None:
            yield frame
            continue
        gain = np.tanh(np.maximum(f @ w + b, 0) @ out + c)
        yield np.clip(
            np.rint(frame + 255 * (d * gain[:, :, None, :]).sum(-1)), 0, 255
        ).astype(np.uint8)

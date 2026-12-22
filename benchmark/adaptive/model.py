"""Predict spatially varying detail gains on top of the frozen square renderer."""

import itertools
from pathlib import Path

import cv2
import numpy as np

from benchmark.parallax_v2.parallax_v2 import corrected_path
from benchmark.parallax_v2.parallax_v2 import predict as render

ROOT = Path(__file__).resolve().parent


def bands(start, cam, K):
    path = corrected_path(cam)
    base = path[0, :3, :3]
    rot = base.T @ path[:, :3, :3]
    shift = (path[:, :3, 3] - path[0, :3, 3]) @ base
    disp = np.linalg.norm(shift, axis=1)
    turn = np.linalg.norm(rot - np.eye(3), axis=(1, 2))
    motion = rot[:, :2, 2] + shift[:, :2]
    speed = np.linalg.norm(np.diff(motion, axis=0, prepend=motion[:1]), axis=1)
    for i, frame in enumerate(render(start, cam, K)):
        if not i:
            yield frame, None, None
            continue
        raw = frame.astype(np.float32) / 255
        levels = [raw] + [cv2.GaussianBlur(raw, (0, 0), s) for s in (1.0, 2.5, 6.0)]
        detail = np.stack([a - b for a, b in itertools.pairwise(levels)], axis=-1)
        contrast = cv2.GaussianBlur(np.abs(detail.mean(2)), (0, 0), 1.6)
        f = np.empty((128, 128, 6), np.float32)
        f[:, :, :3] = np.log1p(contrast * 80)
        f[:, :, 3:] = np.log1p([disp[i] * 100, turn[i] * 10, speed[i] * 100])
        yield frame, f, detail


def predict(start, cam, K):
    if start.shape != (128, 128, 3):
        raise ValueError("Requires square 128 pixel BGR input")
    with np.load(ROOT / "gains.npz", allow_pickle=False) as data:
        w, b, out, c = [data[key] for key in ("w", "b", "out", "c")]
    for frame, f, detail in bands(start, cam, K):
        if f is None or not np.any(f[:, :, 3:]):
            yield frame
            continue
        gain = np.tanh(np.maximum(f @ w + b, 0) @ out + c)
        yield np.clip(
            np.rint(frame + 255 * (detail * gain[:, :, None, :]).sum(-1)), 0, 255
        ).astype(np.uint8)

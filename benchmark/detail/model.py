"""Parallax Detail. Native 640 × 360 views with a higher frequency residual."""

import cv2
import numpy as np

from benchmark.parallax_v2.parallax_v2 import _blur, _coarse, _warp, corrected_path


def _wide(start, path, K):
    """Reproject the original image in a fine band over a five-plane base."""
    size = (640, 360)
    coarse = cv2.resize(start, (128, 128), interpolation=cv2.INTER_AREA)
    low_k = np.diag([128 / 640, 128 / 360, 1.0]) @ K
    low = _coarse(coarse, path, low_k)
    next(low)
    yield start
    if len(path) < 2:
        return

    intr = K.copy()
    intr[:, :2, 2] -= 0.5
    R = path[0, :3, :3].T @ path[:, :3, :3]
    t = (path[:, :3, 3] - path[0, :3, 3]) @ path[0, :3, :3]
    # Use native pixels for the fine layer. Fine structure loses alignment
    # before the coarse silhouette as the projection uncertainty increases.
    f = intr[0, (0, 1), (0, 1)]
    flow = (R[:, :2, 2] + t[:, :2]) * f
    velocity = np.linalg.norm(np.gradient(flow, axis=0), axis=1)
    disparity = np.linalg.norm(t * np.array([*f, 210.0]), axis=1)
    turn = np.linalg.norm(R - np.eye(3), axis=(1, 2)) / np.sqrt(2)
    uncertainty = np.hypot(0.42 * disparity, 11 * turn) + 0.12 * velocity
    texture = start.astype(np.float32) - cv2.resize(
        coarse.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
    )
    # Modest antialiasing suppresses unstable grain in near-stationary views.
    fine = _blur(texture, 0.65)
    for i, small in enumerate(low, 1):
        if np.max(np.abs(path[i] - path[0])) < 1e-10 and np.array_equal(K[0], K[i]):
            yield start
            continue
        base = cv2.resize(
            small.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
        )
        weight = 0.95 / (1 + (uncertainty[i] / 1.4) ** 2)
        if weight > 0.025 and t[i, 2] < 1:
            surface = np.eye(3) * (1 - t[i, 2])
            surface[:, 2] += t[i]
            H = intr[0] @ surface @ R[i] @ np.linalg.inv(intr[i])
            detail = _warp(fine, H, cv2.BORDER_CONSTANT)
            base += weight * detail
        yield np.clip(np.rint(base), 0, 255).astype(np.uint8)


def predict(start, cam, K):
    """Yield BGR frames for one uint8 image and a complete OpenCV c2w path.

    K contains pixel intrinsics at the resolution of start. Translation is
    approximately metric. Only the initial frame and camera inputs are read.
    """
    start = np.asarray(start)
    cam = np.asarray(cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if start.shape != (360, 640, 3) or start.dtype != np.uint8:
        raise ValueError("Expected 640 × 360 BGR uint8 input")
    if cam.ndim != 3 or cam.shape[1:] != (4, 4) or not len(cam):
        raise ValueError("Supply at least one 4 × 4 camera-to-world matrix")
    if (
        K.shape != (len(cam), 3, 3)
        or not np.isfinite(K).all()
        or not np.isfinite(cam).all()
    ):
        raise ValueError("Supply one finite pose and intrinsic matrix per frame")
    if np.any(K[:, (0, 1), (0, 1)] <= 0) or np.any(np.linalg.det(K) == 0):
        raise ValueError("Intrinsics must be invertible with positive focal lengths")
    path = corrected_path(cam)
    yield from _wide(start, path, K)

"""Monocular reprojection for tabletop scenes and handheld camera sweeps.

Inputs are one BGR image, camera-to-world matrices and pinhole intrinsics.
This model assumes a short pause near the first view, approximate camera
scale, and a camera that turns around the operator. A translated dolly shot
or an independently moving foreground can violate those assumptions.
"""

import cv2
import numpy as np


def _rotation(matrices):
    """Return the closest proper rotation to each interpolated orientation."""
    u, _, vt = np.linalg.svd(matrices)
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def corrected_path(cam):
    """Denoise an already supplied camera path, returning a separate float64 array.

    The complete camera trajectory can be known in advance. This function
    receives no images. It assumes OpenCV axes, approximate metre units and
    a 16:9 view resampled to a square image.
    """
    path = np.array(cam, dtype=np.float64, copy=True)
    if len(path) < 2:
        return path

    # Treat the first pose as a potentially noisy initialization. Within the
    # next five samples, identify the smallest apparent shift at unit depth.
    # A rotation and lateral translation can cancel in the image.
    prefix = path[1:6]
    origin = path[0, :3, :3]
    rays = origin.T @ prefix[:, :3, 2, None]
    offsets = (prefix[:, :3, 3] - path[0, :3, 3]) @ origin
    aspect = np.array([1.0, 16.0 / 9.0])
    shift = (rays[:, :2, 0] + offsets[:, :2]) * aspect
    reference = prefix[np.argmin(np.sum(shift**2, axis=1))]
    angle = np.linalg.norm(reference[:3, :3] - origin) / np.sqrt(2.0)
    lateral = np.linalg.norm(reference[:2, 3] - path[0, :2, 3])
    trust = 1.0 / (1.0 + (angle / 0.1) ** 4 + (lateral / 0.05) ** 4)
    path[0, :3, :4] += trust * (reference[:3, :4] - path[0, :3, :4])
    path[0, :3, :3] = _rotation(path[0, :3, :3])

    # Weight small displacements by their apparent size. A third of a degree
    # near the center corresponds to approximately half a pixel at this scale.
    base = path[0, :3, :3].copy()
    rotation = base.T @ path[:, :3, :3]
    t = (path[:, :3, 3] - path[0, :3, 3]) @ base
    flow = np.linalg.norm((rotation[:, :2, 2] + t[:, :2]) * aspect, axis=1)
    magnitude = np.linalg.norm(rotation - np.eye(3), axis=(1, 2)) / np.sqrt(2.0)
    motion = (
        (flow / np.deg2rad(0.35)) ** 2
        + (magnitude / 0.05) ** 2
        + (np.linalg.norm(t[:, :2], axis=1) / 0.05) ** 2
        + (t[:, 2] / 0.2) ** 2
    )
    gain = motion / (1.0 + motion)
    rotation = _rotation(np.eye(3) + gain[:, None, None] * (rotation - np.eye(3)))
    t *= gain[:, None]

    # Forward translation from monocular tracking is least reliable at rest.
    # For an orbit about a point behind the camera, the axial displacement
    # equals -dot(t_xy, R_xy,z) / (1 + R_z,z). Blend this estimate with the
    # measured translation as the change in viewing direction grows.
    turn2 = np.sum((rotation - np.eye(3)) ** 2, axis=(1, 2)) * 0.5
    sweep = turn2 / (turn2 + 0.35**2)
    orbit = -np.sum(t[:, :2] * rotation[:, :2, 2], axis=1) / np.maximum(
        0.3, 1 + rotation[:, 2, 2]
    )
    t[:, 2] = 0.5 * (orbit + sweep * t[:, 2])
    path[:, :3, :3] = base @ rotation
    path[:, :3, 3] = path[0, :3, 3] + t @ base.T

    # A weak symmetric filter for held poses. Reduce its influence during
    # turns, and project the blended orientations back onto SO(3).
    if len(path) > 2:
        steps = np.linalg.norm(np.diff(path[:, :3, :4], axis=0), axis=(1, 2))
        weight = 0.5 / (1 + (np.maximum(steps[1:], steps[:-1]) / 0.02) ** 2)
        middle = path[1:-1, :3, :4]
        middle += weight[:, None, None] * (
            0.5 * (path[:-2, :3, :4] + path[2:, :3, :4]) - middle
        )
        path[1:-1, :3, :3] = _rotation(middle[:, :, :3])
    return path


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _background(image):
    """Infer smooth surfaces from low-contrast patches outside the center."""
    width = image.shape[1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = np.maximum(0.0, _blur(gray**2, 2.0) - _blur(gray, 2.0) ** 2)
    x = (np.arange(width, dtype=np.float32) + 0.5) / width
    outer = 0.25 + 0.75 * np.clip(np.abs(x - 0.5) * 4, 0.0, 1.0)
    weight = outer[None, :] / np.sqrt(1.0 + variance / 64.0)
    colors = image * weight[:, :, None]
    rows = colors.sum(axis=1, keepdims=True) / weight.sum(axis=1)[:, None, None]
    mean = colors.sum(axis=(0, 1)) / weight.sum()
    local = _blur(colors, 18.0) / _blur(weight, 18.0)[:, :, None]
    return 0.35 * local + 0.45 * _blur(rows, 12.0) + 0.20 * mean


def _warp(image, matrix, border):
    return cv2.warpPerspective(
        image,
        matrix,
        image.shape[1::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=border,
    )


def predict(start, cam, K):
    """Yield one uint8 BGR prediction per pose, including the starting image."""
    path = corrected_path(cam)
    intr = np.asarray(K, dtype=np.float64).copy()
    intr[:, :2, 2] -= 0.5
    image = start.astype(np.float32)
    h, w = start.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    background = _background(image)
    mean = background.mean((0, 1))
    base = path[0, :3, :3].T
    fx, fy = intr[0, 0, 0], intr[0, 1, 1]
    inv = np.linalg.inv(intr)
    planes = ((0.0, 1.0), (0.5, 4.0), (1.0, 6.0), (1.5, 4.0), (2.0, 1.0))
    yield start
    for i in range(1, len(path)):
        rel = base @ path[i, :3, :3]
        t = base @ (path[i, :3, 3] - path[0, :3, 3])
        angle = float(np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)))
        shift = float(
            np.sqrt(
                (fx * t[0]) ** 2 + (fy * t[1]) ** 2 + (w * w + h * h) / 12 * t[2] ** 2
            )
        )
        if angle < 1e-7 and shift < 1e-6 and np.array_equal(intr[i], intr[0]):
            yield start
            continue

        # Average reprojections of a fixed distribution in inverse depth.
        sigma = min(8.0, np.hypot(shift / 6.0, 2.0 * angle) + 0.25)
        mask = np.clip((edge + 1) / (1 + 2 * sigma), 0.0, 1.0).astype(np.float32)
        visible = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
        data = np.dstack((visible * mask[:, :, None], mask))
        rays = rel @ inv[i]
        behind = rays[2, 0] * x + rays[2, 1] * y + rays[2, 2] <= 0
        total = np.zeros_like(data)
        for rho, weight in planes:
            depth = 1.0 - rho * t[2]
            if depth <= 0:
                continue
            plane = np.eye(3) * depth
            plane[:, 2] += rho * t
            total += (weight / 16.0) * _warp(
                data, intr[0] @ plane @ rays, cv2.BORDER_CONSTANT
            )
        total[behind] = 0
        total *= 1.0 / np.sqrt(1.0 + (shift / 24.0) ** 2 + (angle / 1.25) ** 2)

        # For a narrow newly exposed strip, extrapolate the adjacent colors.
        # At larger motions fall back to the broad wall and tabletop profile.
        far = _warp(background, intr[0] @ rays, cv2.BORDER_REPLICATE)
        weight = 1.0 / (1.0 + (angle / 0.22) ** 4 + (shift / 32.0) ** 4)
        plane = np.eye(3) * (1 - t[2])
        plane[:, 2] += t
        nearby = _warp(
            _blur(image, min(10.0, 1.5 + 1.6 * sigma)),
            intr[0] @ plane @ rays,
            cv2.BORDER_REPLICATE,
        )
        bg = far + weight * (nearby - far)
        bg[behind] = mean
        frame = total[:, :, :3] + (1 - total[:, :, 3:]) * bg
        # Attenuate contrast when several incompatible warps overlap.
        uncertainty = 0.4 * float(np.clip((sigma - 1.0) / 2.0, 0.0, 1.0))
        frame += uncertainty * (frame.mean(axis=(0, 1)) - frame)
        yield np.clip(np.rint(frame), 0, 255).astype(np.uint8)

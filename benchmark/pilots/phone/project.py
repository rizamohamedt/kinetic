"""Training-free first-view rendering from recorded poses and initial RGB-D."""

import cv2
import numpy as np

METHODS = ("static", "blur", "rotation", "fixed", "median", "lidar")


def scatter(color, points, K, prior, sigma):
    """Forward project 3D samples and bilinearly scatter onto four pixels.

    Average overlapping samples with inverse-z weights. A smoothed support
    mask attenuates holes and blends unseen regions into a first-image prior.
    """
    h, w = prior.shape[:2]
    target = K @ points
    z = target[2]
    uv = target[:2] / np.maximum(z, 0.001)
    u, v = uv
    good = (z > 0.01) & (u > -1) & (u < w) & (v > -1) & (v < h)
    if not good.any():
        return prior.copy()
    u, v = uv[:, good]
    ix = np.floor(u).astype(np.int32)
    iy = np.floor(v).astype(np.int32)
    dx, dy = u - ix, v - iy
    # One extra row and column on each side absorb samples straddling an edge.
    idx = (iy + 1) * (w + 2) + ix + 1
    indices = (idx[None, :] + np.array([[0], [1], [w + 2], [w + 3]])).ravel()
    wts = np.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))

    def accumulate(values):
        a = np.bincount(indices, weights=values.ravel(), minlength=(w + 2) * (h + 2))
        return a.reshape(h + 2, w + 2)[1:-1, 1:-1]

    support = np.minimum(1.0, accumulate(wts))
    weighted = wts / np.maximum(0.05, z[good])
    density = accumulate(weighted)
    rgb = np.stack([accumulate(weighted * c) for c in color[good].T], axis=2)
    rgb *= (support / np.maximum(density, 1.0e-10))[:, :, None]
    rgba = np.dstack((rgb, support)).astype(np.float32)
    rgba = cv2.GaussianBlur(rgba, (0, 0), sigma)
    return rgba[:, :, :3] + (1.0 - rgba[:, :, 3:4]) * prior


def predict(first, depth, poses, K, dt):
    """Only the initial RGB frame, its metric depth, camera metadata and times."""

    def quantize(rgb):
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    h, w = first.shape[:2]
    rgb = first.astype(np.float32)
    color = rgb.reshape(-1, 3)
    prior = 0.5 * cv2.GaussianBlur(rgb, (0, 0), 16.0) + 0.5 * rgb.mean(axis=(0, 1))
    y, x = np.indices((h, w))
    pixels = np.stack((x.ravel(), y.ravel(), np.ones(h * w)))
    rays = np.linalg.inv(K[0]) @ pixels
    median = float(np.nanmedian(depth))
    if not np.isfinite(median) or median <= 0:
        raise ValueError("No valid first-frame depth")
    actual = np.where(np.isfinite(depth), depth, median).reshape(1, -1)
    for j in range(1, len(poses)):
        # Express each source ray in the new camera's coordinates.
        camera = poses[j, :3, :3].T
        rotated = camera @ poses[0, :3, :3] @ rays
        shift = (camera @ (poses[0, :3, 3] - poses[j, :3, 3]))[:, None]
        sigma = 1.5 * np.sqrt(dt[j])

        def render(points, target_K=K[j], width=sigma):
            return quantize(scatter(color, points, target_K, prior, width))

        yield {
            "static": first,
            "blur": quantize(cv2.GaussianBlur(rgb, (0, 0), sigma)),
            "rotation": render(rotated),
            "fixed": render(0.75 * rotated + shift),
            "median": render(median * rotated + shift),
            "lidar": render(actual * rotated + shift),
        }

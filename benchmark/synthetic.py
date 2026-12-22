"""Single-image reprojection baseline for synthetic MemoBench camera paths."""

import cv2
import numpy as np


def _foreground(image, x, y):
    """Weak prior for smooth, neutral-colored equipment at the lower side edges."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    neutral = 1 - np.clip(np.ptp(image, axis=2) / 60, 0, 1)
    detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.0))
    smooth = 1 - np.clip(detail / 15, 0, 1)
    side = np.clip((np.abs((x + 0.5) / w - 0.5) - 0.16) / 0.16, 0, 1)
    low = np.clip(((y + 0.5) / h - 0.10) / 0.30, 0, 1)
    return side * low * cv2.GaussianBlur(neutral * smooth, (0, 0), 5.0)


def predict(start, cam, K):
    """Yield one BGR image per pose. Inputs are the initial BGR image, c2w and K."""
    h, w = start.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    pixels = np.stack([x.ravel(), y.ravel(), np.ones(w * h, np.float32)])
    image = start.astype(np.float32)
    keep = _foreground(image, x, y)[:, :, None]

    # Unseen directions get a smooth color profile indexed by elevation.
    rows = cv2.reduce(image, 1, cv2.REDUCE_AVG)
    profile = 0.8 * cv2.GaussianBlur(
        rows, (1, 0), 12.0, borderType=cv2.BORDER_REPLICATE
    )
    profile += 0.2 * rows.mean(axis=(0, 1))

    R, pos = cam[:, :3, :3], cam[:, :3, 3]
    intr = K.copy()
    intr[:, :2, 2] -= 0.5  # center of the first pixel is (0, 0) in OpenCV
    rays = (R @ np.linalg.inv(intr)).astype(np.float32)
    to_first = (intr[0] @ R[0].T).astype(np.float32)
    offsets = ((pos - pos[0]) @ to_first.T).astype(np.float32)
    pitch = np.arcsin(np.clip(float(R[0, 2, 2]), -1.0, 1.0))
    lens = intr[0].astype(np.float32)

    # Use world z=0 as floor if plausible, otherwise assume a 1.6 m eye height.
    height0 = float(pos[0, 2]) if 1.3 <= pos[0, 2] <= 2.0 else 1.6
    # Average three coarse geometries (backdrop distance, eye height factor, weight).
    planes = ((25.0, 1.0, 0.5), (50.0, 0.9, 0.25), (15.0, 1.1, 0.25))

    for i in range(len(cam)):
        if i == 0 or (
            np.max(np.abs(cam[i] - cam[0])) <= 1e-5
            and np.max(np.abs(K[i] - K[0])) <= 1e-5
        ):
            yield start
            continue

        world = rays[i] @ pixels
        down = np.arctan2(-world[2], np.hypot(world[0], world[1]))
        elevation = np.clip(down + pitch, -1.35, 1.35)
        row = (
            (lens[1, 1] * np.tan(elevation) + lens[1, 2])
            .astype(np.float32)
            .reshape(h, w)
        )
        fill = cv2.remap(
            profile,
            np.zeros_like(row),
            row,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        projected = to_first @ world
        shift = offsets[i]
        render = np.zeros_like(image)
        for distance, factor, weight in planes:
            # Intersect each ray with the nearer of a horizontal floor and backdrop.
            height = max(0.5, float(height0 * factor + pos[i, 2] - pos[0, 2]))
            inv_depth = np.maximum(-world[2] / height, 1.0 / distance)
            q = projected + shift[:, None] * inv_depth
            z = np.maximum(q[2], 0.01)
            u, v = (q[:2] / z).reshape(2, h, w)
            edge = np.minimum(np.minimum(u, w - 1 - u), np.minimum(v, h - 1 - v))
            edge[q[2].reshape(h, w) < 0.01] = -1
            src = cv2.remap(
                start, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

            # Fade toward the elevation profile when depth uncertainty causes parallax.
            sensitivity = np.hypot(shift[0] - u * shift[2], shift[1] - v * shift[2])
            spread = sensitivity * (inv_depth / z).reshape(h, w)
            trust = np.clip(edge + 1, 0, 1) / (1 + spread / 40.0)
            render += weight * (fill + trust[:, :, None] * (src - fill))

        render += keep * (image - render)
        yield np.clip(np.rint(render), 0, 255).astype(np.uint8)

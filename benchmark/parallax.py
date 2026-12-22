"""Analytic 128-square first-view extrapolator. Uses no fitted parameters."""

import cv2
import numpy as np


def _scene_prior(image):
    """Smoothly extend the source, emphasizing the sides over central objects."""
    h, w = image.shape[:2]
    # A low-frequency copy preserves coarse color differences on the left and right.
    thumb = cv2.resize(image, (5, 9), interpolation=cv2.INTER_AREA)
    low = cv2.resize(thumb, (w, h), interpolation=cv2.INTER_LINEAR)
    # A horizontal band estimate for a tabletop and the wall behind it.
    outside = (thumb[:, :1] + thumb[:, -1:]) * 0.5
    rows = (outside + thumb.mean(axis=1, keepdims=True)) * 0.5
    rows = cv2.resize(rows, (1, h), interpolation=cv2.INTER_LINEAR)
    return 0.5 * rows + 0.25 * low + 0.25 * image.mean(axis=(0, 1))


def predict(start, cam, K):
    """Yield 81 BGR frames using the initial image and supplied camera path.

    Approximate an unknown scene with a fixed prior over frontoparallel planes.
    The inverse depths are distributed around 1 in the camera path's units.
    The weighted average blurs mostly along the uncertain parallax direction.
    The only scene color observations come from the input image.
    """
    h, w = start.shape[:2]
    image = start.astype(np.float32)
    prior = _scene_prior(image)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    edges = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    eye = np.eye(3)
    source = cam[0, :3, :3].T
    # Binomial quadrature: mean inverse depth 1, spread 0.5, including infinity.
    planes = ((0.0, 1), (0.5, 4), (1.0, 6), (1.5, 4), (2.0, 1))
    yield start
    for j in range(1, len(cam)):
        # Camera j expressed in the initial camera's frame.
        R = source @ cam[j, :3, :3]
        t = source @ (cam[j, :3, 3] - cam[0, :3, 3])
        fx, fy = K[0, 0, 0], K[0, 1, 1]
        rot = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        # RMS shift at unit depth over the image, for translation alone.
        shift = np.sqrt(
            (fx * t[0]) ** 2 + (fy * t[1]) ** 2 + ((w * w + h * h) / 12) * t[2] ** 2
        )
        # Pose/plane uncertainty grows with motion. At small motion preserve detail.
        sigma = min(8.0, np.hypot(shift / 6, rot * 2) + 0.25)
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
        mask = np.clip((edges + 1) / (1 + 2 * sigma), 0, 1).astype(np.float32)
        data = np.dstack((blurred * mask[..., None], mask)).astype(np.float32)
        proj = R @ np.linalg.inv(K[j])
        # Rays hitting a plane behind the camera should not reappear mirrored.
        behind = proj[2, 0] * x + proj[2, 1] * y + proj[2, 2] <= 0
        blend = np.zeros_like(data)
        for rho, weight in planes:
            if 1 - rho * t[2] <= 0:
                continue
            # For a plane Z_0 = 1/rho, solve (t + s*ray)_z = Z_0.
            M = (1 - rho * t[2]) * eye
            M[:, 2] += rho * t
            H = K[0] @ M @ proj
            sample = cv2.warpPerspective(
                data,
                H,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
            )
            blend += sample * (weight / 16)
        blend[behind] = 0
        confidence = 1 / np.sqrt(1 + (shift / 24) ** 2 + (rot / 1.25) ** 2)
        blend *= confidence
        # Extend the low-frequency background according to the viewing direction.
        # No depth is needed for the far-field estimate.
        bg = cv2.warpPerspective(
            prior,
            K[0] @ proj,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        bg[behind] = prior.mean(axis=(0, 1))
        pred = blend[:, :, :3] + (1 - blend[:, :, 3:4]) * bg
        yield np.clip(np.rint(pred), 0, 255).astype(np.uint8)

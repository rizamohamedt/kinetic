"""Fixed geometric predictors. Only the starting image and camera path are inputs."""

import cv2
import numpy as np

METHODS = ("frozen", "blur", "thumbnail", "rotate", "bands", "pose")


def predictions(start, cam, K):
    """Yield 81 sets of BGR uint8 arrays. No fitting, future RGB or depth."""
    h, w = start.shape[:2]
    r = cam[:, :3, :3]
    d = np.linalg.norm(cam[:, :3, 3] - cam[0, :3, 3], axis=1)
    d = d / max(1e-7, d.max())
    mean = np.array(cv2.mean(start)[:3], np.float32)
    soft = cv2.GaussianBlur(start, (0, 0), 5.0)
    # A separate still-image control has just 16 x 9 samples of the starting view.
    thumb = cv2.resize(
        cv2.resize(start, (16, 9), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    # A very smooth horizontal color profile fills areas outside the original view.
    rows = cv2.reduce(start, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F)
    rows = cv2.GaussianBlur(rows, (1, 121), sigmaX=0, sigmaY=26.0)
    sky = 0.78 * rows + 0.22 * mean
    # Fade at the source boundary instead of extending the edge of the photo.
    X = np.arange(w, dtype=np.float32)
    Y = np.arange(h, dtype=np.float32)[:, None]
    taper = np.clip(
        np.minimum(np.minimum(X, w - 1 - X), np.minimum(Y, h - 1 - Y)) / 36.0, 0, 1
    )
    smooth = cv2.GaussianBlur(start, (0, 0), 11.0)
    # Warp premultiplied colors and the confidence mask in one interpolation.
    near = np.dstack([soft.astype(np.float32) * taper[:, :, None], taper])
    far = np.dstack([smooth.astype(np.float32) * taper[:, :, None], taper])
    # Reuse the unblurred first view only if the two cameras coincide.
    at_start = (np.max(np.abs(cam - cam[0]), axis=(1, 2)) <= 1e-5) & (
        np.max(np.abs(K - K[0]), axis=(1, 2)) <= 1e-5
    )
    for j in range(len(cam)):
        if j == 0:
            yield (start,) * len(METHODS)
            continue
        # Destination rays expressed in camera 0, with no translation.
        H = K[0] @ r[0].T @ r[j] @ np.linalg.inv(K[j])
        behind = H[2, 0] * X + H[2, 1] * Y + H[2, 2] <= 0.0
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        rot = cv2.warpPerspective(
            soft, H, (w, h), flags=flags, borderValue=tuple(mean.tolist())
        )
        rot[behind] = np.rint(mean).astype(np.uint8)
        # Larger displacement leads to less trust in exact geometric alignment.
        alpha = float(d[j])
        src = cv2.addWeighted(near, 1 - alpha, far, alpha, 0)
        out = cv2.warpPerspective(src, H, (w, h), flags=flags)
        out[behind] = 0.0
        weight = 0.95 - 0.50 * alpha
        pred = out[:, :, :3] * weight + sky * (1 - weight * out[:, :, 3:4])
        bands = np.clip(np.rint(pred), 0, 255).astype(np.uint8)
        yield start, soft, thumb, rot, bands, start if at_start[j] else bands

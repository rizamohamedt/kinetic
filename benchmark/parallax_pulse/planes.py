import cv2
import numpy as np

from benchmark.parallax_v2.parallax_v2 import _blur, corrected_path


def planes(start, cam, K, indices, frames):
    c = corrected_path(cam)
    r = c[0, :3, :3].T @ c[:, :3, :3]
    t = (c[:, :3, 3] - c[0, :3, 3]) @ c[0, :3, :3]
    f = K[0, (0, 1), (0, 1)]
    motion = (r[:, :2, 2] + 0.8 * t[:, :2]) * f
    speed = np.linalg.norm(np.diff(motion, axis=0, prepend=motion[:1]), axis=1)
    mag = np.linalg.norm(motion, axis=1)
    turn = np.linalg.norm(r - np.eye(3), axis=(1, 2))
    shift = np.linalg.norm(t * [75, 134, 54], axis=1)
    back = np.maximum.accumulate(mag) - mag
    y, x = np.indices((128, 128), dtype=np.float32)
    intr = K.copy()
    intr[:, :2, 2] -= 0.5
    original = start.astype(np.float32) / 255
    for i, frame in zip(indices, frames, strict=True):
        if i == 0 or turn[i] > 0.98 or (turn[i] < 1e-7 and shift[i] < 1e-6):
            yield frame, None, None
            continue
        a = frame.astype(np.float32) / 255
        inv = r[i] @ np.linalg.inv(intr[i])
        residuals = []
        # Project at several inverse depths with two bandwidths.
        for rho in [0, 0.32, 0.56, 0.8, 1.04, 1.36, 1.8]:
            m = np.eye(3) * (1 - rho * t[i, 2])
            m[:, 2] += rho * t[i]
            H = intr[0] @ m @ inv
            p = cv2.warpPerspective(original, H, (128, 128), flags=17, borderMode=1)
            if rho == 0.8:
                u, v = cv2.perspectiveTransform(np.stack([x, y], -1), H).transpose(
                    2, 0, 1
                )
            low = _blur(p, 2.1)
            residuals.extend([p - low, low - _blur(low, 6)])
        base = _blur(a, 2)
        residuals.extend(
            [
                a - base,
                base - _blur(a, 6),
                _blur(a, 6) - _blur(a, 16),
                (_blur(original, 5) - base) / (1 + (mag[i] / 4) ** 2),
            ]
        )
        d = np.stack(residuals, axis=-1).astype(np.float32)
        lum = d.mean(2) if d.ndim == 4 else d
        contrast = _blur(np.abs(lum), 2.5)
        feats = np.empty((128, 128, 36), np.float32)
        feats[:, :, :18] = np.log1p(contrast * 50)
        feats[:, :, 18] = np.clip((u - 64) / 64, -2, 2) ** 2
        feats[:, :, 19] = np.clip((v - 64) / 64, -2, 2)
        feats[:, :, 20] = np.clip(
            np.minimum.reduce([u, v, 127 - u, 127 - v]) / 12, -1, 1
        )
        feats[:, :, 21] = (y - 64) / 64
        feats[:, :, 22] = np.abs(x - 64) / 64
        feats[:, :, 23] = a.mean(2) if a.ndim == 3 else a
        feats[:, :, 24:] = np.log1p(
            [
                mag[i],
                speed[i],
                turn[i] * 10,
                shift[i],
                back[i] * 0.1,
                abs(t[i, 2]) * 50,
                abs(t[i, 1]) * 100,
                abs(t[i, 0]) * 75,
                abs(motion[i, 0]),
                abs(motion[i, 1]),
                abs(r[i, 1, 0]) * 50,
                i * 0.1,
            ]
        )
        yield frame, feats, d

import cv2
import numpy as np

from benchmark.parallax_v2.parallax_v2 import _blur, corrected_path


def layers(start, cam, K, frames):
    c = corrected_path(cam)
    r = c[0, :3, :3].T @ c[:, :3, :3]
    t = (c[:, :3, 3] - c[0, :3, 3]) @ c[0, :3, :3]
    f = K[0, (0, 1), (0, 1)]
    motion = (r[:, :2, 2] + 0.8 * t[:, :2]) * f
    speed = np.linalg.norm(np.diff(motion, axis=0, prepend=motion[:1]), axis=1)
    mag = np.linalg.norm(motion, axis=1)
    turn = np.linalg.norm(r - np.eye(3), axis=(1, 2))
    shift = np.linalg.norm(t, axis=1)
    back = np.maximum.accumulate(mag) - mag
    y, x = np.indices((128, 128), dtype=np.float32)
    center = np.exp(-(((x - 64) / 29) ** 2) - ((y - 68) / 51) ** 4)
    intr = K.copy()
    intr[:, :2, 2] -= 0.5
    original = start.astype(np.float32) / 255
    for i, frame in enumerate(frames):
        if not i or (turn[i] < 1e-7 and shift[i] < 1e-7 and np.array_equal(K[i], K[0])):
            yield frame, None, None
            continue
        a = frame.astype(np.float32) / 255
        # Project fine structure under two depth assumptions.
        inv = r[i] @ np.linalg.inv(intr[i])
        residuals = []
        l1 = _blur(a, 0.9)
        l2 = _blur(a, 2.4)
        l3 = _blur(a, 6.0)
        residuals.extend([a - l1, l1 - l2, l2 - l3, l3 - _blur(a, 15.0)])
        for rho in [0.48, 1.12]:
            if mag[i] < 46 and r[i, 2, 2] > 0.70:
                m = np.eye(3) * (1 - rho * t[i, 2])
                m[:, 2] += rho * t[i]
                H = intr[0] @ m @ inv
                p = cv2.warpPerspective(original, H, (128, 128), flags=17, borderMode=1)
                residuals.append(p - _blur(p, 2.0))
            else:
                residuals.append(np.zeros_like(a))
        residuals.append((original - a) / (1 + (mag[i] / 3) ** 2))
        residuals.append((_blur(original, 16.0) - l3) * min(1.0, mag[i] / 36))
        residuals = np.stack(residuals, axis=-1).astype(np.float32)
        feats = np.empty((128, 128, 18), np.float32)
        # Estimate local disagreement across bands and depth hypotheses.
        contrast = _blur(np.abs(residuals.mean(2)), 1.8)
        feats[:, :, :8] = np.log1p(contrast * 55)
        feats[:, :, 8] = center
        feats[:, :, 9] = y / 128
        feats[:, :, 10] = a.mean(2)
        feats[:, :, 11] = a.max(2) - a.min(2)
        feats[:, :, 12] = np.clip((x - 64 + motion[i, 0]) / 64, -2, 2) ** 2
        feats[:, :, 13:] = np.log1p(
            [mag[i], speed[i], turn[i] * 10, shift[i] * 100, back[i] * 0.1]
        )
        yield frame, feats, residuals

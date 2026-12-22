import cv2
import numpy as np

from benchmark.parallax_align.model import features


def context(cam, a, j):
    x, s = features(cam, a, j)
    r = cam[0, :3, :3].T @ cam[:, :3, :3]
    t = (cam[:, :3, 3] - cam[0, :3, 3]) @ cam[0, :3, :3]
    p = np.column_stack((r[:, :2, 2], t, r[:, 1, 0])) * [75, 134, 75, 134, 64, 64]

    def delta(l):
        return np.column_stack((l, l[:, :2] + l[:, 2:4]))

    bands = []
    for d in [1, 3, 7]:
        u = p[np.minimum(len(cam) - 1, np.arange(len(cam)) + d)]
        v = p[np.maximum(0, np.arange(len(cam)) - d)]
        bands.extend([delta((u - v) / (2 * d)), delta((u + v - 2 * p) / d)])
    bands.append(delta(p - cv2.GaussianBlur(p, (1, 0), 2.5)))
    z = np.concatenate(bands, 1)
    y = np.arcsinh((z[j] - z[a]) / 0.75)
    return np.column_stack([x[:, :56], y]).astype("f"), np.tile(s[:8], 14)


def adaptive(cam, a, j):
    x, _ = context(cam, a, j)
    r = cam[0, :3, :3].T @ cam[:, :3, :3]
    t = (cam[:, :3, 3] - cam[0, :3, 3]) @ cam[0, :3, :3]
    p = np.column_stack((r[:, :2, 2], t, r[:, 1, 0])) * [75, 134, 75, 134, 64, 64]
    # Scale rotation/translation ratios by apparent travel at different lags.
    stats = []
    for lag in [1, 5, 18]:
        d = p[lag:] - p[:-lag] if len(p) > lag else p * 0
        rot = np.linalg.norm(d[:, :2], axis=1)
        trans = np.linalg.norm(d[:, 2:4], axis=1)
        den = 0.2 + np.median(rot + trans)
        stats.extend(
            [
                np.log1p(den),
                np.median(trans) / den * 3,
                np.median(np.abs(d[:, 4])) / den * 5,
                np.median(np.linalg.norm(d[:, :2] + d[:, 2:4], axis=1)) / den * 3,
            ]
        )
    v = np.concatenate(
        (x[:, :24], x[:, 56:88], np.broadcast_to(stats, (len(x), len(stats)))), axis=1
    )
    return v.astype("f"), np.array([-1, 1, -1, 1, 1, -1, -1, 1] * 7 + [1] * 12, "f")

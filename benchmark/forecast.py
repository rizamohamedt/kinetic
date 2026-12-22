"""View synthesis from one still and the prescribed camera path. No learning."""

import cv2
import numpy as np
import rapid, parallax, synthetic


def is_sim(cam):
    # Real cameras in this release are relative to the initial coordinate system.
    return not np.allclose(cam[0], np.eye(4), atol=0.1, rtol=0)


def with_depth(start, cam, K, z, base):
    """Reproject the estimated point cloud at three fixed metric scales.

    Forward splat with soft visibility. Ambiguous or unseen areas fall back
    to the analytic prediction. z is a frozen net's estimate from start only.
    """
    h, w = start.shape[:2]
    sim = is_sim(cam)
    k = K.copy()
    k[:, :2, 2] -= 0.5
    r = cam[:, :3, :3]
    t = cam[:, :3, 3]
    yy, xx = np.indices((h, w), np.float32)
    ray = np.stack([xx.ravel(), yy.ravel(), np.ones(h * w, np.float32)])
    depth = np.maximum(0.035, z.ravel())
    coords = (r[0] @ np.linalg.inv(k[0]) @ ray).astype(np.float32) * depth
    src = start.reshape(-1, 3).astype(np.float32)
    center = np.median(depth)
    if sim:
        keep = synthetic._foreground(start.astype(np.float32), xx, yy)[:, :, None]
    for j, backup in enumerate(base):
        if (
            np.max(np.abs(cam[j] - cam[0])) <= 1e-5
            and np.max(np.abs(K[j] - K[0])) <= 1e-5
        ):
            yield start
            continue
        p = (k[j] @ r[j].T).astype(np.float32)
        a = p @ coords
        shift = p @ (t[0] - t[j]).astype(np.float32)
        rgb = np.zeros((h, w, 3), np.float32)
        density = np.zeros((h, w), np.float32)
        for scale, weight in ((0.72, 0.25), (1.0, 0.5), (1.4, 0.25)):
            b = a + shift[:, None] / scale
            u, v = b[:2] / np.maximum(0.01, b[2])
            m = (b[2] > 0.015) & (u > -0.999) & (v > -0.999) & (u < w) & (v < h)
            if not m.any():
                continue
            x, y = u[m], v[m]
            ix = np.floor(x).astype(np.int32)
            iy = np.floor(y).astype(np.int32)
            fx = x - ix
            fy = y - iy
            # All splats land inside the padded image.
            index = ((iy + 1) * (w + 2) + ix + 1)[None, :] + np.array(
                [[0], [1], [w + 2], [w + 3]]
            )
            index = index.ravel()
            vis = np.clip(center / np.maximum(b[2, m], 0.05), 0.35, 4.0)
            alphas = (
                np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
                * vis
            )
            sw = np.bincount(
                index, weights=alphas.ravel(), minlength=(w + 2) * (h + 2)
            ).reshape(h + 2, w + 2)[1:-1, 1:-1]
            col = src[m]
            weighted = np.stack(
                [
                    np.bincount(
                        index, weights=(alphas * c).ravel(), minlength=(w + 2) * (h + 2)
                    ).reshape(h + 2, w + 2)[1:-1, 1:-1]
                    for c in col.T
                ],
                axis=2,
            )
            rgb += weight * weighted
            density += weight * sw
        if density.max() <= 0:
            yield backup
            continue
        motion = np.linalg.norm(shift[:2] - shift[2] * k[j, :2, 2]) / center
        sigma = min(4.0, 0.35 + 0.12 * motion)
        rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
        density = cv2.GaussianBlur(density, (0, 0), sigma)[:, :, None]
        blend = rgb / np.maximum(0.00001, density)
        alpha = (
            (0.74 if sim else 0.8)
            * np.clip(2.5 * density, 0, 1)
            / (1 + (motion / 65.0) ** 2)
        )
        if sim:
            alpha *= 1 - keep
        yield np.clip(np.rint(backup + (blend - backup) * alpha), 0, 255).astype(
            np.uint8
        )


def generate(start, cam, K, z=None):
    engine = synthetic if is_sim(cam) else parallax
    return engine.predict(start, cam, K)


def predictions(start, cam, K, z=None):
    h, w = start.shape[:2]
    thumb = cv2.resize(cv2.resize(start, (16, 9), interpolation=cv2.INTER_AREA), (w, h))
    pred = rapid.predict(start, cam, K)
    geo = generate(start, cam, K)
    if z is None:
        for j, b in enumerate(geo):
            yield start, thumb if j else start, pred[j], b
    else:
        geo = list(geo)
        for j, d in enumerate(with_depth(start, cam, K, z, geo)):
            yield start, thumb if j else start, pred[j], geo[j], d


METHODS = ["frozen", "thumbnail", "rapid", "geometry", "depth"]

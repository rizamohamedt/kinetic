"""First-image geometric predictor for native 128 × 128 MemoBench synthetic video.

Camera-to-world poses use OpenCV axes in a z-up world. The optional depth map
must be *estimated solely from start*. Depth only helps isolate near objects.
With no map the predictor uses a geometric foreground shape prior. Neither
path receives RGB images beyond the first, scene metadata or ground truth.
"""

import cv2
import numpy as np


def _profile(values, weights):
    """Average over bearing and smooth over elevation."""
    rows = np.sum(values * weights, axis=1, keepdims=True) / np.sum(
        weights, axis=1, keepdims=True
    )
    smooth = cv2.GaussianBlur(rows, (1, 0), 10.0, borderType=cv2.BORDER_REPLICATE)
    return 0.9 * smooth + 0.1 * rows.mean(axis=(0, 1))


def _nearest(z, rays, height, y):
    """Suppress ground points and require a depth gap to the rest of the image."""
    distance = np.asarray(z, dtype=np.float32)
    if (
        distance.shape != y.shape
        or not np.isfinite(distance).all()
        or distance.min() <= 0
    ):
        raise ValueError(
            "z must be a positive finite first-frame depth estimate shaped like start[..., 0]"
        )
    near, middle = np.percentile(distance[30:80], [3, 60]).astype(np.float32)
    down = -rays[2].reshape(y.shape) * distance
    floor = max(0.5, float(np.percentile(down[96:], 70)))
    altitude = down * (height / floor)
    mask = np.clip((near * 1.65 - distance) / (near * 0.45), 0.0, 1.0)
    mask *= np.clip((middle / near - 1.4) * 1.75, 0.0, 1.0)
    mask *= np.clip(1.5 * (1 - altitude / height), 0.0, 1.0)
    mask *= np.clip((y - 10) / 13, 0.0, 1.0)
    return cv2.GaussianBlur(mask, (0, 0), 1.0)


def _foreground(image, x, y):
    """A weak color cue for smooth equipment seen at the sides of the frame."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    neutral = 1 - np.clip(np.ptp(image, axis=2) / 60, 0, 1)
    detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.0))
    smooth = 1 - np.clip(detail / 15, 0, 1)
    side = np.clip((np.abs((x + 0.5) / w - 0.5) - 0.16) / 0.16, 0, 1)
    low = np.clip(((y + 0.5) / h - 0.10) / 0.30, 0, 1)
    return side * low * cv2.GaussianBlur(neutral * smooth, (0, 0), 5.0)


def _pivot(relative, delta, lens, prior, close, x, y):
    """Solve (I - R) p = t on camera x,z for a nearby yaw pivot."""
    a, b = 1.0 - relative[0, 0], relative[0, 2]
    length2 = a * a + b * b
    if length2 <= 0.0001 or abs(delta[1]) >= 0.075:
        return 0.0, prior
    cx = float((a * delta[0] + b * delta[2]) / length2)
    cz = float((-b * delta[0] + a * delta[2]) / length2)
    confidence = float(np.clip((0.92 - np.hypot(cx, cz)) / 0.4, 0, 1))
    if not (0.12 < cz < 0.9) or confidence <= 0:
        return 0.0, prior
    xc = lens[0, 2] + lens[0, 0] * (cx / cz)
    if close is not None:
        # Restrict nearby objects to a band around the projected pivot.
        band = np.clip(2 - np.abs(x - xc) * cz / (lens[0, 0] * 0.2), 0, 1)
        object_mask = close * band
    else:
        # Coarse head-sized ellipse for an over-the-shoulder camera.
        rx = float(lens[0, 0] * 0.085 * np.hypot(1.0, cx / cz) / cz)
        ry = float(lens[1, 1] * 0.11 / cz)
        radius = np.hypot((x - xc) / rx, (y - lens[1, 2]) / ry)
        object_mask = np.clip(2.4 - 1.75 * radius, 0, 1)
    return confidence, prior + confidence * (object_mask - prior)


def predict(start, cam, K, z=None):
    """Yield uint8 BGR frames for the given poses, including the initial frame.

    z optionally supplies the estimated optical-axis depth from the first
    frame. The development evaluation used Depth Anything V2 Small Outdoor.
    """
    h, w = start.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    pixels = np.stack([x.ravel(), y.ravel(), np.ones(w * h, np.float32)])
    image = start.astype(np.float32)
    exposure = np.log(image + 10.0)
    rotation, pos = cam[:, :3, :3], cam[:, :3, 3]
    intr = K.copy()
    intr[:, :2, 2] -= 0.5
    rays = (rotation @ np.linalg.inv(intr)).astype(np.float32)
    lens = intr[0].astype(np.float32)
    to_first = (intr[0] @ rotation[0].T).astype(np.float32)
    offsets = ((pos - pos[0]) @ to_first.T).astype(np.float32)
    pitch = float(np.arcsin(np.clip(rotation[0, 2, 2], -1.0, 1.0)))
    height = float(pos[0, 2]) if 1.3 <= pos[0, 2] <= 2.0 else 1.6

    neutral = _foreground(image, x, y)
    if z is not None:
        close = _nearest(z, rays[0] @ pixels, height, y)
        edge = np.clip((np.abs((x + 0.5) / w - 0.5) - 0.225) / 0.1, 0, 1)
        prior = close * edge * max(0.0, 1.0 - abs(pitch) * 4.0)
        keep = neutral * 0.2 * (1 - prior) + prior * 0.75
    else:
        close = None
        prior = np.zeros_like(x)
        keep = neutral * 0.45

    # A regularized harmonic mean resists isolated bright surfaces and
    # preserves shadows. For small motions, favor a brighter local profile.
    shadow = 1.0 / _profile(1.0 / (image + 3.0), np.ones_like(x)[:, :, None]) - 3.0
    local = _profile(np.sqrt(image), (1 - 0.85 * prior)[:, :, None]) ** 2
    planes = ((25.0, 1.0, 0.5), (50.0, 0.9, 0.25), (15.0, 1.1, 0.25))

    for i in range(len(cam)):
        if i == 0 or (
            np.max(np.abs(cam[i] - cam[0])) <= 1e-5
            and np.max(np.abs(K[i] - K[0])) <= 1e-5
        ):
            yield start
            continue
        delta = rotation[0].T @ (pos[i] - pos[0])
        relative = rotation[0].T @ rotation[i]
        travel = float(np.linalg.norm(pos[i] - pos[0]))
        turn = float(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        arc, active = _pivot(relative, delta, lens, prior, close, x, y)
        steady = arc + (1 - arc) / (1 + (travel / 0.9) ** 2)
        slope = steady * min(1.0, 0.5 + float(np.mean(active)) * 5)
        lit = shadow + (local - shadow) * slope

        # Look up unseen directions by their elevation relative to the horizon.
        world = rays[i] @ pixels
        down = np.arctan2(-world[2], np.hypot(world[0], world[1]))
        elevation = np.clip(down + pitch, -1.35, 1.35)
        row = (lens[1, 1] * np.tan(elevation) + lens[1, 2]).reshape(h, w)
        fill = cv2.remap(
            lit,
            np.zeros_like(row),
            row,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        fill = np.log(fill + 10.0)
        projected = to_first @ world
        shift = offsets[i]
        render = np.zeros_like(image)
        for distance, factor, weight in planes:
            # Blend plausible intersections with a floor and a distant backdrop.
            eye = max(0.5, float(height * factor + pos[i, 2] - pos[0, 2]))
            inv_depth = np.maximum(-world[2] / eye, 1.0 / distance)
            q = projected + shift[:, None] * inv_depth
            depth = np.maximum(q[2], 0.01)
            u, v = (q[:2] / depth).reshape(2, h, w)
            edge = np.minimum(np.minimum(u, w - 1 - u), np.minimum(v, h - 1 - v))
            edge[q[2].reshape(h, w) < 0.01] = -1
            src = cv2.remap(
                exposure, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            sensitivity = np.hypot(shift[0] - u * shift[2], shift[1] - v * shift[2])
            spread = sensitivity * (inv_depth / depth).reshape(h, w)
            # A quadratic falloff at small translations preserves subtle parallax.
            spread *= min(1.0, travel / 2.0)
            fade = 1.0 + 2.75 * min(1.0, travel + turn)
            trust = np.clip((edge + 1) / fade, 0, 1) / (1 + spread / 40.0)
            # Remove the projected copy of a camera-attached object.
            moving = cv2.remap(
                active, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            trust *= 1 - moving * (0.4 + 0.6 * steady) * np.clip(
                np.hypot(u - x, v - y) / 7, 0, 1
            )
            render += weight * (fill + trust[:, :, None] * (src - fill))

        blur = min(6.0, 0.14 * travel)
        if blur > 0.12:
            render = cv2.GaussianBlur(render, (0, 0), blur)
        render = np.exp(render) - 10.0

        # Screen-space retention is strongest when a nearby pivot is plausible.
        softness = 0.05 + min(4.0, 0.55 * (travel + turn) * (1 - arc))
        anchor = cv2.GaussianBlur(image, (0, 0), softness)
        flat = max(0.0, 1.0 - float(abs(rotation[i, 2, 2] - rotation[0, 2, 2])) * 9)
        hold = (1 - active) * keep + active * (0.12 + 0.88 * steady) * flat
        render += hold[:, :, None] * (anchor - render)
        yield np.clip(np.rint(render), 0, 255).astype(np.uint8)

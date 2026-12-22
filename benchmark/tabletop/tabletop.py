"""Tabletop extension of the native Real3 renderer.

The geometry comes from the supplied poses and intrinsics. A color heuristic
models a transient object entering the top of a tabletop image. No depth,
future images, clip labels or fitted models are used.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from real3 import _background, _blur, _warp, corrected_path


def _occluder_delta(start):
    """Estimate the surface behind a small colorful patch at the top edge."""
    hue, saturation, value = cv2.cvtColor(start, cv2.COLOR_BGR2HSV).transpose(2, 0, 1)
    warm = (hue < 14) | (hue > 160)
    colorful = (warm & (saturation > 42)) | (saturation > 96)
    mask = (colorful & (value > 48)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    area = stats[:, cv2.CC_STAT_AREA]
    near_top = stats[:, cv2.CC_STAT_TOP] < 2
    small = (area > 35) & (area < 2200) & (stats[:, cv2.CC_STAT_HEIGHT] < 50)
    selected = near_top & small
    selected[0] = False
    region = cv2.dilate(selected[labels].astype(np.uint8), np.ones((11, 11), np.uint8))
    if not region.any():
        return np.zeros_like(start, dtype=np.float32)
    strength = _blur(region.astype(np.float32), 2.5)
    fill = cv2.inpaint(start, region, 5.0, cv2.INPAINT_NS).astype(np.float32)
    return (fill - start.astype(np.float32)) * strength[:, :, None]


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
    # The central object can change while it is outside the field of view.
    # Estimate that uncertainty from how far the camera has looked away.
    center = np.exp(
        -(((x - 0.5 * w) / (0.2 * w)) ** 4) - ((y - 0.57 * h) / (0.38 * h)) ** 4
    )
    rel_all = base @ path[:, :3, :3]
    offsets = (path[:, :3, 3] - path[0, :3, 3]) @ base.T
    flow = (rel_all[:, :2, 2] + offsets[:, :2]) * np.array([fx, fy])
    distance = np.linalg.norm(flow, axis=1)
    returned = np.clip(
        (np.maximum.accumulate(distance) - distance) / (0.35 * w), 0.0, 1.0
    )
    velocity = np.gradient(flow, axis=0) if len(path) > 1 else np.zeros_like(flow)
    # The lower portion is more likely to contain the tabletop. A sloping
    # surface adds an inverse-depth term that grows toward the lower edge.
    vertical = (y - 63.5) / 63.5
    extra_depth = 0.6 * np.maximum(0, vertical - 0.2)
    rx = (x - intr[0, 0, 2]) / fx
    ry = (y - intr[0, 1, 2]) / fy
    occluder = _occluder_delta(start)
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
        # A hand or implement may move out of view. Fade the candidate
        # region toward the inpainted surface over the opening frames.
        decay = 0.95 * (1.0 - np.exp(-i / 7.0))
        source = (image + decay * occluder).astype(np.float32)
        visible = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma)

        # First-order parallax from the sloped surface plus a rolling shutter
        # approximation. The assumed top-to-bottom readout spans a quarter
        # of one time step. Both terms apply in source-image coordinates.
        dx = fx * (t[0] - rx * t[2]) * extra_depth
        dy = fy * (t[1] - ry * t[2]) * extra_depth
        dx += 0.125 * velocity[i, 0] * vertical
        dy += 0.125 * velocity[i, 1] * vertical
        visible = cv2.remap(
            visible,
            (x + dx).astype(np.float32),
            (y + dy).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        data = np.dstack((visible * mask[:, :, None], mask))
        rays = rel @ inv[i]
        behind = rays[2, 0] * x + rays[2, 1] * y + rays[2, 2] <= 0
        total = np.zeros_like(data)
        # Narrow the inverse-depth distribution around the first view.
        near = 1.0 / (1.0 + (angle / 0.18) ** 4 + (shift / 9.0) ** 4)
        for rho, weight in planes:
            rho = 1.0 + (rho - 1.0) * (1.0 - 0.5 * near)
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
        # Wider sweeps lose source coverage. Smooth ghost edges and regions
        # with weak contrast, retaining well-supported edges close to home.
        frame += 0.8 * (1.0 - weight) * (_blur(frame, 5.0) - frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        var = np.maximum(0.0, _blur(gray * gray, 1.5) - _blur(gray, 1.5) ** 2)
        amount = 0.6 * float(np.clip((sigma - 0.3) / 0.9, 0.0, 1.0))
        frame += amount * (_blur(frame, 4.0) - frame) / (1.0 + var[:, :, None] / 45.0)

        # Upon returning, mix in a little background illumination at the
        # projected object. This only modifies low spatial frequencies.
        if returned[i] > 0.0:
            location = _warp(center, intr[0] @ plane @ rays, cv2.BORDER_CONSTANT)
            ambient = background - _blur(frame, 6.0)
            frame += 0.25 * returned[i] * location[:, :, None] * ambient

        # Approximate the exposure with a symmetric three-sample shutter.
        v = np.clip(velocity[i], -24.0, 24.0)
        if np.linalg.norm(v) > 0.1:
            a = np.array([[1.0, 0.0, v[0] * 0.14], [0.0, 1.0, v[1] * 0.14]])
            lead = cv2.warpAffine(
                frame,
                a,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            a[:, 2] *= -1
            trail = cv2.warpAffine(
                frame,
                a,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            frame = 0.5 * frame + 0.25 * (lead + trail)
        yield np.clip(np.rint(frame), 0, 255).astype(np.uint8)

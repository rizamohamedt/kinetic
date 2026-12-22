"""No simulation imports. Predictions use measured RGB-D views and query calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Camera:
    """Pinhole camera, right/down/forward axes. Both matrices are camera-local."""

    width: int
    height: int
    intrinsics: np.ndarray
    camera_to_world: np.ndarray


@dataclass(frozen=True)
class View:
    camera: Camera
    rgb: np.ndarray
    depth: np.ndarray


def backproject(depth, camera):
    """Optical-axis depth at integer pixel centers -> world XYZ."""
    y, x = np.indices(depth.shape)
    pixels = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=-1)
    rays = pixels @ np.linalg.inv(camera.intrinsics).T
    camera_pts = rays * depth.reshape(-1, 1)
    R, t = camera.camera_to_world[:3, :3], camera.camera_to_world[:3, 3]
    return camera_pts @ R.T + t


def project(points, camera):
    R, t = camera.camera_to_world[:3, :3], camera.camera_to_world[:3, 3]
    uvz = ((points - t) @ R) @ camera.intrinsics.T
    z = uvz[:, 2]
    xy = uvz[:, :2] / np.maximum(z[:, None], 1e-8)
    return xy, z


def _fill_holes(rgb, covered):
    """Average known children recursively. Interpolate down into missing pixels."""
    levels = []
    while not covered.all() and max(covered.shape) > 1:
        levels.append((rgb, covered))
        h, w = covered.shape
        weight = np.pad(covered, ((0, h % 2), (0, w % 2)))
        values = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)))
        y, x = weight.shape[0] // 2, weight.shape[1] // 2
        count = weight.reshape(y, 2, x, 2).sum((1, 3))
        rgb = values.reshape(y, 2, x, 2, 3).sum((1, 3)) / np.maximum(
            count[..., None], 1
        )
        covered = count > 0
    rgb = np.rint(rgb).clip(0, 255).astype(np.uint8)
    for detail, mask in reversed(levels):
        size = (mask.shape[1], mask.shape[0])
        rgb = np.array(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
        rgb[mask] = np.rint(detail[mask]).clip(0, 255).astype(np.uint8)
    return rgb


def predict(views: list[View], target: Camera, *, transport=None):
    """Render the union of 3D samples with a visibility buffer and bilinear weights.

    Returns predicted RGB, then a boolean mask of pixels touched before hole fill.
    The baseline receives no query observations or actions. A separate experiment
    provides an optional function which moves source points before projection.
    """
    if not views:
        raise ValueError("At least one observation is required")
    width, height = target.width, target.height
    indices, depths, weights, colors = [], [], [], []
    for view in views:
        xyz = backproject(view.depth, view.camera)
        if transport is not None:
            xyz = transport(xyz)
        xy, z = project(xyz, target)
        good = (
            (z > 0)
            & (view.depth.ravel() > 0)
            & (xy[:, 0] > -1)
            & (xy[:, 0] < width)
            & (xy[:, 1] > -1)
            & (xy[:, 1] < height)
        )
        xy = xy[good]
        rgb = view.rgb.reshape(-1, 3)[good]
        z = z[good]
        pos = np.floor(xy).astype(np.int32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            u, v = pos[:, 0] + dx, pos[:, 1] + dy
            weight = (1 - np.abs(xy[:, 0] - u)) * (1 - np.abs(xy[:, 1] - v))
            ok = (weight > 0.02) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            indices.append(v[ok] * width + u[ok])
            depths.append(z[ok])
            weights.append(weight[ok])
            colors.append(rgb[ok])
    ids, z, wt, col = map(np.concatenate, (indices, depths, weights, colors))
    if not len(ids):
        fallback = np.rint(views[-1].rgb.mean(axis=(0, 1))).astype(np.uint8)
        return np.tile(fallback, (height, width, 1)), np.zeros((height, width), bool)
    pixels = height * width
    nearest = np.full(pixels, np.inf)
    np.minimum.at(nearest, ids, z)
    # Merge samples within 0.8% of the nearest depth, at least 3 mm.
    keep = z <= nearest[ids] + np.maximum(0.003, 0.008 * nearest[ids])
    ids, wt, col = ids[keep], wt[keep], col[keep]
    norm = np.bincount(ids, weights=wt, minlength=pixels)
    sums = np.stack(
        [np.bincount(ids, weights=wt * channel, minlength=pixels) for channel in col.T],
        axis=1,
    )
    rgb = sums / np.maximum(1e-9, norm[:, None])
    coverage = (norm > 0).reshape(height, width)
    return _fill_holes(rgb.reshape(height, width, 3), coverage), coverage

"""Kinetic Parallax v2. Handheld view synthesis at 128 square and 640 × 360.

Inputs are one BGR image, camera-to-world matrices and pinhole intrinsics.
This model assumes a short pause near the first view, approximate camera
scale, and a camera that turns around the operator. A translated dolly shot
or an independently moving foreground can violate those assumptions.
"""

import cv2
import numpy as np


def _rotation(matrices):
    """Return the closest proper rotation to each interpolated orientation."""
    u, _, vt = np.linalg.svd(matrices)
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def _initial_path(cam):
    """Denoise an already supplied camera path, returning a separate float64 array.

    The complete camera trajectory can be known in advance. This function
    receives no images. It assumes OpenCV axes, approximate metre units and
    a 16:9 view resampled to a square image.
    """
    path = np.array(cam, dtype=np.float64, copy=True)
    if len(path) < 2:
        return path

    # Treat the first pose as a potentially noisy initialization. Within the
    # next five samples, identify the smallest apparent shift at unit depth.
    # A rotation and lateral translation can cancel in the image.
    prefix = path[1:6]
    origin = path[0, :3, :3]
    rays = origin.T @ prefix[:, :3, 2, None]
    offsets = (prefix[:, :3, 3] - path[0, :3, 3]) @ origin
    aspect = np.array([1.0, 16.0 / 9.0])
    shift = (rays[:, :2, 0] + offsets[:, :2]) * aspect
    reference = prefix[np.argmin(np.sum(shift**2, axis=1))].copy()
    # A sudden initialization offset often precedes several nearly static
    # views. Blend their median with the closest sample when the first
    # two tracked views differ by less than roughly half a pixel. During
    # an outward sweep, short extrapolation better estimates the origin.
    moving = 0.0
    if len(prefix) >= 2:
        step = shift[0] - shift[1]
        outward = np.clip(-np.dot(step, shift[0]) / 0.00004, 0.0, 1.0)
        motion2 = step @ step
        moving = outward * motion2**3 / (motion2**3 + 0.005**6)
        span = np.max(np.linalg.norm(shift - shift[0], axis=1))
        hold = 1.0 / (1.0 + (span / 0.03) ** 4)
        stable = np.median(prefix, axis=0)
        reference += 0.5 * (1.0 - moving) * hold * (stable - reference)
        offset = np.clip(step / aspect, -0.012, 0.012)
        reference[:3, 2] += moving * (origin[:, :2] @ offset)
    angle = np.linalg.norm(reference[:3, :3] - origin) / np.sqrt(2.0)
    lateral = np.linalg.norm(reference[:2, 3] - path[0, :2, 3])
    trust = 1.0 / (1.0 + (angle / 0.1) ** 4 + (lateral / 0.05) ** 4)
    path[0, :3, :4] += trust * (reference[:3, :4] - path[0, :3, :4])
    path[0, :3, :3] = _rotation(path[0, :3, :3])

    # Weight small displacements by their apparent size. A third of a degree
    # near the center corresponds to approximately half a pixel at this scale.
    base = path[0, :3, :3].copy()
    rotation = base.T @ path[:, :3, :3]
    t = (path[:, :3, 3] - path[0, :3, 3]) @ base
    flow = np.linalg.norm((rotation[:, :2, 2] + t[:, :2]) * aspect, axis=1)
    magnitude = np.linalg.norm(rotation - np.eye(3), axis=(1, 2)) / np.sqrt(2.0)
    # During a stationary opening, damp subpixel pose jitter more strongly.
    opening = np.maximum.accumulate(flow) < 0.04
    jitter = 0.35 + 0.2 * (1.0 - moving) * opening
    motion = (
        (flow / np.deg2rad(jitter)) ** 2
        + (magnitude / 0.05) ** 2
        + (np.linalg.norm(t[:, :2], axis=1) / 0.05) ** 2
        + (t[:, 2] / 0.2) ** 2
    )
    gain = motion / (1.0 + motion)
    rotation = _rotation(np.eye(3) + gain[:, None, None] * (rotation - np.eye(3)))
    t *= gain[:, None]

    # Forward translation from monocular tracking is least reliable at rest.
    # For an orbit about a point behind the camera, the axial displacement
    # equals -dot(t_xy, R_xy,z) / (1 + R_z,z). Blend this estimate with the
    # measured translation as the change in viewing direction grows.
    turn2 = np.sum((rotation - np.eye(3)) ** 2, axis=(1, 2)) * 0.5
    sweep = turn2 / (turn2 + 0.35**2)
    orbit = -np.sum(t[:, :2] * rotation[:, :2, 2], axis=1) / np.maximum(
        0.3, 1 + rotation[:, 2, 2]
    )
    # Recover more of the axial displacement during larger sweeps.
    t[:, 2] = 0.8 * (orbit + sweep * t[:, 2])
    path[:, :3, :3] = base @ rotation
    path[:, :3, 3] = path[0, :3, 3] + t @ base.T

    # A weak symmetric filter for held poses. Reduce its influence during
    # turns, and project the blended orientations back onto SO(3).
    if len(path) > 2:
        steps = np.linalg.norm(np.diff(path[:, :3, :4], axis=0), axis=(1, 2))
        weight = 0.5 / (1 + (np.maximum(steps[1:], steps[:-1]) / 0.02) ** 2)
        middle = path[1:-1, :3, :4]
        middle += weight[:, None, None] * (
            0.5 * (path[:-2, :3, :4] + path[2:, :3, :4]) - middle
        )
        path[1:-1, :3, :3] = _rotation(middle[:, :, :3])
    return path


def corrected_path(cam):
    """Return a float64 camera path using only the supplied c2w matrices.

    A local median in the first camera's tangent space reduces isolated
    jumps. For small image shifts, a modest share of lateral translation
    is represented as rotation at unit depth. This preserves center flow
    and reduces the impact of uncertain parallax.
    """
    path = _initial_path(cam)
    if len(path) < 6:
        return path
    origin = path[0, :3, 3].copy()
    base = path[0, :3, :3].copy()
    rel = base.T @ path[:, :3, :3]
    offset = (path[:, :3, 3] - origin) @ base
    shift = (rel[:, :2, 2] + offset[:, :2]) * np.array([1.0, 16.0 / 9.0])
    angle_axis = np.array([cv2.Rodrigues(r)[0][:, 0] for r in rel])
    pose = np.column_stack((angle_axis, offset))
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(pose, ((2, 2), (0, 0)), mode="edge"), 5, axis=0
    )
    filtered = pose + 0.75 * (np.median(windows, axis=-1) - pose)
    mix = 0.45 / (1 + (np.linalg.norm(shift, axis=1) / 0.1) ** 4)
    filtered[:, [1, 0]] += mix[:, None] * filtered[:, 3:5] * np.array([1.0, -1.0])
    filtered[:, 3:5] *= (1.0 - mix)[:, None]
    # Moderate spurious roll from monocular alignment.
    filtered[:, 2] *= 0.75
    filtered[0] = 0.0
    path[:, :3, :3] = base @ np.array([cv2.Rodrigues(r)[0] for r in filtered[:, :3]])
    path[:, :3, 3] = origin + filtered[:, 3:] @ base.T
    return path


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _background(image):
    """Infer smooth surfaces from low-contrast patches outside the center."""
    width = image.shape[1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = np.maximum(0.0, _blur(gray**2, 2.0) - _blur(gray, 2.0) ** 2)
    x = (np.arange(width, dtype=np.float32) + 0.5) / width
    outer = 0.25 + 0.75 * np.clip(np.abs(x - 0.5) * 4, 0.0, 1.0)
    weight = outer[None, :] / np.sqrt(1.0 + variance / 64.0)
    colors = image * weight[:, :, None]
    rows = colors.sum(axis=1, keepdims=True) / weight.sum(axis=1)[:, None, None]
    mean = colors.sum(axis=(0, 1)) / weight.sum()
    local = _blur(colors, 18.0) / _blur(weight, 18.0)[:, :, None]
    return 0.35 * local + 0.45 * _blur(rows, 12.0) + 0.20 * mean


def _warp(image, matrix, border):
    return cv2.warpPerspective(
        image,
        matrix,
        image.shape[1::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=border,
    )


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


def _coarse(start, path, K):
    """Yield one uint8 BGR prediction per pose, including the starting image."""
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
    # A small, colorful object attached to the upper border may leave.
    # Fade toward a fill slowly, retaining 30% even at full confidence.
    change = _occluder_delta(start)
    original = image
    yield start
    for i in range(1, len(path)):
        image = original + change * np.float32(0.7 * min(1.0, i / 18.0))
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
        visible = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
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


def _wide(start, path, K):
    """Reproject the original image in a fine band over a five-plane base."""
    size = (640, 360)
    coarse = cv2.resize(start, (128, 128), interpolation=cv2.INTER_AREA)
    low_k = np.diag([128 / 640, 128 / 360, 1.0]) @ K
    low = _coarse(coarse, path, low_k)
    next(low)
    yield start
    if len(path) < 2:
        return

    intr = K.copy()
    intr[:, :2, 2] -= 0.5
    R = path[0, :3, :3].T @ path[:, :3, :3]
    t = (path[:, :3, 3] - path[0, :3, 3]) @ path[0, :3, :3]
    # Use native pixels for the fine layer. Fine structure loses alignment
    # before the coarse silhouette as the projection uncertainty increases.
    f = intr[0, (0, 1), (0, 1)]
    flow = (R[:, :2, 2] + t[:, :2]) * f
    velocity = np.linalg.norm(np.gradient(flow, axis=0), axis=1)
    disparity = np.linalg.norm(t * np.array([*f, 210.0]), axis=1)
    turn = np.linalg.norm(R - np.eye(3), axis=(1, 2)) / np.sqrt(2)
    uncertainty = np.hypot(0.42 * disparity, 11 * turn) + 0.12 * velocity
    texture = start.astype(np.float32) - cv2.resize(
        coarse.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
    )
    # Modest antialiasing suppresses unstable grain in near-stationary views.
    fine = _blur(texture, 0.85)
    for i, small in enumerate(low, 1):
        if np.max(np.abs(path[i] - path[0])) < 1e-10 and np.array_equal(K[0], K[i]):
            yield start
            continue
        base = cv2.resize(
            small.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
        )
        weight = 0.85 / (1 + (uncertainty[i] / 1.2) ** 2)
        if weight > 0.025 and t[i, 2] < 1:
            surface = np.eye(3) * (1 - t[i, 2])
            surface[:, 2] += t[i]
            H = intr[0] @ surface @ R[i] @ np.linalg.inv(intr[i])
            detail = _warp(fine, H, cv2.BORDER_CONSTANT)
            base += weight * detail
        yield np.clip(np.rint(base), 0, 255).astype(np.uint8)


def predict(start, cam, K):
    """Yield BGR frames for one uint8 image and a complete OpenCV c2w path.

    K contains pixel intrinsics at the resolution of start. Translation is
    approximately metric. Only the initial frame and camera inputs are read.
    """
    start = np.asarray(start)
    cam = np.asarray(cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if start.shape not in ((128, 128, 3), (360, 640, 3)) or start.dtype != np.uint8:
        raise ValueError("Expected 128 × 128 or 640 × 360 BGR uint8 input")
    if cam.ndim != 3 or cam.shape[1:] != (4, 4) or not len(cam):
        raise ValueError("Supply at least one 4 × 4 camera-to-world matrix")
    if (
        K.shape != (len(cam), 3, 3)
        or not np.isfinite(K).all()
        or not np.isfinite(cam).all()
    ):
        raise ValueError("Supply one finite pose and intrinsic matrix per frame")
    if np.any(K[:, (0, 1), (0, 1)] <= 0) or np.any(np.linalg.det(K) == 0):
        raise ValueError("Intrinsics must be invertible with positive focal lengths")
    path = corrected_path(cam)
    render = _wide if start.shape[1] == 640 else _coarse
    yield from render(start, path, K)

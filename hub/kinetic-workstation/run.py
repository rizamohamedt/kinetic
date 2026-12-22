"""Run Kinetic Workstation locally on a single RGB image and a camera path."""

import argparse
from pathlib import Path

import numpy as np
from workstation import revised


def demo():
    """A calibration grid with a contrasting tile and a sideways camera sweep."""
    y, x = np.indices((128, 128))
    tile = (x - 69) ** 2 + (y - 79) ** 2 < 17**2
    first = np.zeros((128, 128, 3), np.uint8)
    first[:] = [25, 50, 70]
    first[((x // 16 + y // 16) % 2) == 0] = [112, 197, 201]
    first[tile] = [254, 138, 47]
    K = np.array([[104.0, 0.0, 63.5], [0.0, 104.0, 63.5], [0.0, 0.0, 1.0]])
    cam = np.tile(np.eye(4), (81, 1, 1))
    cam[:, 0, 3] = 0.12 * np.sin(np.linspace(0, 2 * np.pi, len(cam)))

    # Optical forward points along world +Y towards the tabletop.
    cam[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    return first, cam, K, np.arange(81) / 30.0


def predict(first, cam, K, time_s):
    """Return an RGB byte stack including the input at index zero."""
    if first.shape != (128, 128, 3) or first.dtype != np.uint8:
        raise ValueError("first must be RGB uint8 of shape (128, 128, 3)")
    cam, K, time_s = (np.asarray(a, dtype=np.float64) for a in (cam, K, time_s))
    if cam.ndim != 3 or cam.shape[1:] != (4, 4) or len(cam) < 2:
        raise ValueError("cam must contain at least two 4 x 4 poses")
    if not all(np.isfinite(a).all() for a in (cam, K, time_s)):
        raise ValueError("Camera metadata and times must be finite")
    R = cam[:, :3, :3]
    if not (
        np.allclose(cam[:, 3], [0, 0, 0, 1], atol=1e-5)
        and np.allclose(R.swapaxes(1, 2) @ R, np.eye(3), atol=1e-3)
        and np.allclose(np.linalg.det(R), 1.0, atol=1e-3)
    ):
        raise ValueError("Use rigid camera-to-world transforms")
    if time_s.shape != (len(cam),) or (np.diff(time_s) <= 0).any():
        raise ValueError("Supply one strictly increasing timestamp per pose")
    dt = time_s - time_s[0]
    if dt[-1] > 3600:
        raise ValueError("Use short clips with timestamps in seconds")

    if K.shape != (3, 3):
        raise ValueError("This model uses a fixed 3 x 3 K")

    if (
        not np.allclose(K[..., 2, :], [0, 0, 1])
        or np.any(K[..., 0, 0] <= 0)
        or np.any(K[..., 1, 1] <= 0)
        or np.any(np.linalg.det(K) <= 0)
    ):
        raise ValueError("Use pinhole intrinsics in 128 x 128 pixel coordinates")

    timestamps = np.rint(dt * 1e9).astype(np.int64)
    frames = (workstation for _, workstation in revised(first, cam, K, timestamps))

    return np.stack([first, *frames])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", type=Path)
    g.add_argument("--demo", action="store_true")
    p.add_argument("--output", type=Path, default=Path("prediction.npy"))
    args = p.parse_args()
    if args.demo:
        values = demo()
    else:
        with np.load(args.input, allow_pickle=False) as src:
            values = src["first"], src["cam"], src["K"], src["time_s"]
    frames = predict(*values)
    np.save(args.output, frames, allow_pickle=False)
    print(args.output, frames.shape, frames.dtype)

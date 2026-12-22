"""Render from one 128 × 128 BGR image and an explicit camera trajectory."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def demo(kind="synthetic"):
    """Use a checkerboard and a smooth turn with a return to the first view."""
    y, x = np.indices((128, 128))
    tiles = ((x // 16 + y // 16) % 2)[..., None]
    first = np.where(tiles, [175, 82, 19], [145, 215, 242]).astype(np.uint8)
    first[(x - 58) ** 2 + (y - 59) ** 2 < 24**2] = [78, 86, 239]
    first[(x - 58) ** 2 + (y - 59) ** 2 < 16**2] = [55, 40, 30]
    t = np.linspace(0.0, 1.0, 81)
    sweep = np.sin(np.pi * t) ** 2
    angle = 0.32 * sweep
    c, s = np.cos(angle), np.sin(angle)
    cam = np.tile(np.eye(4), (len(t), 1, 1))
    cam[:, 0, 0] = cam[:, 2, 2] = c
    cam[:, 0, 2], cam[:, 2, 0] = s, -s
    if kind == "synthetic":
        # Look down world +Y with world +Z up, camera +Y down.
        mount = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]])
        cam[:, 0, 3] = 0.7 * sweep
        cam = mount @ cam
    elif kind == "handheld":
        cam[:, 0, 3] = 0.15 * s
        cam[:, 2, 3] = 0.15 * (c - 1)
    else:
        raise ValueError("Expected synthetic or handheld demo")
    cam[-1] = cam[0]
    K = np.tile([[80.0, 0, 64.0], [0, 142.0, 64.0], [0, 0, 1.0]], (len(t), 1, 1))
    return first, cam, K


def predict(first, cam, K, scene="auto", workers=1):
    """Return a uint8 BGR stack with the supplied image at index zero."""
    first = np.asarray(first)
    cam = np.asarray(cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if first.shape != (128, 128, 3) or first.dtype != np.uint8:
        raise ValueError("Expected first as a 128 × 128 × 3 uint8 BGR array")
    if cam.ndim != 3 or cam.shape[1:] != (4, 4) or not 1 <= len(cam) <= 2048:
        raise ValueError("Expected 1 to 2048 camera-to-world matrices of size 4 × 4")
    if K.shape != (len(cam), 3, 3):
        raise ValueError("Expected one 3 × 3 intrinsic matrix per pose")
    if not np.isfinite(cam).all() or not np.isfinite(K).all():
        raise ValueError("Camera values must be finite")
    if np.any(K[:, (0, 1), (0, 1)] <= 0) or np.any(np.linalg.det(K) == 0):
        raise ValueError("Intrinsics need positive focal lengths and an inverse")
    if not 1 <= workers <= 6:
        raise ValueError("Choose 1 to 6 FastSyn workers")
    if scene == "auto":
        relative = np.allclose(cam[0], np.eye(4), rtol=0, atol=0.1)
        scene = "handheld" if relative else "outdoor"
    if scene == "handheld":
        import real3

        return np.stack(list(real3.predict(first, cam, K)))
    if scene != "outdoor":
        raise ValueError("Unknown scene. Choose auto, handheld or outdoor")
    library = HERE / "libfastsyn.so"
    sources = [HERE / name for name in ("fastsyn.py", "fastsyn.cpp", "workers.h")]
    if not library.exists() or any(
        f.stat().st_mtime_ns > library.stat().st_mtime_ns for f in sources
    ):
        subprocess.run([sys.executable, "-B", str(sources[0])], check=True)
    import fastsyn

    return fastsyn.predict(first, cam, K, workers=workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="NPZ containing first, cam and K")
    source.add_argument(
        "--demo", nargs="?", choices=["synthetic", "handheld"], const="synthetic"
    )
    parser.add_argument(
        "--scene", choices=["auto", "handheld", "outdoor"], default="auto"
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 7), default=1, help="FastSyn threads"
    )
    parser.add_argument("--output", type=Path, default=Path("prediction.npy"))
    args = parser.parse_args()
    if args.output.suffix != ".npy":
        parser.error("--output must end in .npy")
    if args.demo:
        values = demo(args.demo)
    else:
        with np.load(args.input, allow_pickle=False) as data:
            values = data["first"], data["cam"], data["K"]
    frames = predict(*values, scene=args.scene, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, frames, allow_pickle=False)
    print(args.output, frames.shape, frames.dtype)


if __name__ == "__main__":
    main()

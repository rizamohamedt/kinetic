"""Offline inference for Sprint. Output and inputs use BGR byte order."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def demo():
    y, x = np.indices((128, 128))
    first = np.stack((2 * x, 2 * y, 210 * ((x // 16 + y // 16) % 2)), -1).astype("uint8")
    cam = np.tile(np.eye(4), (81, 1, 1))
    cam[:, 0, 3] = 0.15 * np.sin(np.linspace(0, np.pi, len(cam)))
    k = np.tile([[104., 0, 63.5], [0, 104., 63.5], [0, 0, 1.]], (81, 1, 1))
    return first, cam, k


def predict(first, cam, K, scene="auto", workers=6):
    if first.shape != (128, 128, 3) or first.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR 128 x 128")
    if not (0 < len(cam) <= 2048 and cam.shape == (len(cam), 4, 4)
            and K.shape == (len(cam), 3, 3) and 1 <= workers <= 6):
        raise ValueError("Use T camera poses and T intrinsics with 1–6 workers")
    if not np.isfinite(cam).all() or not np.isfinite(K).all():
        raise ValueError("Non-finite camera values")
    for name in ("handheld", "fastsyn"):
        if not (HERE / f"lib{name}.so").exists():
            subprocess.run([sys.executable, str(HERE / f"{name}.py")], check=True)
    import handheld, fastsyn
    if scene == "auto":
        scene = "handheld" if np.allclose(cam[0], np.eye(4), rtol=0, atol=0.1) else "outdoor"
    return {"outdoor": fastsyn, "handheld": handheld}[scene].predict(first, cam, K, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", type=Path)
    g.add_argument("--demo", action="store_true")
    p.add_argument("--scene", choices=["auto", "handheld", "outdoor"], default="auto")
    p.add_argument("--output", type=Path, default=Path("prediction.npy"))
    args = p.parse_args()
    if args.demo:
        values = demo()
    else:
        with np.load(args.input, allow_pickle=False) as src:
            values = src["first"], src["cam"], src["K"]
    frames = predict(*values, scene=args.scene)
    np.save(args.output, frames, allow_pickle=False)
    print(args.output, frames.shape, frames.dtype)

"""Render from one BGR image and an explicit camera trajectory."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def chart():
    """Draw the wide lens calibration target using OpenCV primitives."""
    import cv2

    canvas = np.full((360, 640, 3), (229, 239, 245), np.uint8)
    navy = (55, 37, 29)
    red = (41, 75, 231)
    cream = (229, 239, 245)
    for x in range(20, 640, 20):
        for y in range(20, 360, 20):
            cv2.circle(canvas, (x, y), 1, (186, 199, 206), -1)
    for x in (24, 576):
        for y in (24, 296):
            cv2.rectangle(canvas, (x, y), (x + 40, y + 40), navy, -1)
            cv2.rectangle(canvas, (x + 7, y + 7), (x + 33, y + 33), cream, -1)
            cv2.rectangle(canvas, (x + 14, y + 14), (x + 26, y + 26), navy, -1)
    for x in range(84, 560, 8):
        h = 14 if (x - 84) % 40 == 0 else 6
        cv2.line(canvas, (x, 24), (x, 24 + h), navy, 1)
        cv2.line(canvas, (x, 336), (x, 336 - h), navy, 1)
    for x in (44, 596):
        for y in range(82, 288, 10):
            cv2.line(canvas, (x - 5, y), (x + 5, y), navy, 1)
    for r, color in [
        (123, navy),
        (119, cream),
        (106, red),
        (67, cream),
        (48, navy),
        (16, cream),
        (8, red),
    ]:
        cv2.circle(canvas, (320, 180), r, color, -1, cv2.LINE_AA)
    for i in range(6):
        for j in range(6):
            if (i + j) % 2 == 0:
                cv2.rectangle(
                    canvas,
                    (80 + i * 16, 132 + j * 16),
                    (95 + i * 16, 147 + j * 16),
                    navy,
                    -1,
                )
    for i in range(8):
        cv2.ellipse(
            canvas, (511, 180), (51, 51), i * 45, 0, 22.5, navy, -1, cv2.LINE_AA
        )
    for text, x in [("KINETIC", 87), ("V2 / 01", 475)]:
        cv2.putText(
            canvas, text, (x, 259), cv2.FONT_HERSHEY_DUPLEX, 0.6, navy, 1, cv2.LINE_AA
        )
    return canvas


def demo(kind="synthetic"):
    """Use a checkerboard and a smooth turn with a return to the first view."""
    y, x = np.indices((128, 128))
    tiles = ((x // 16 + y // 16) % 2)[..., None]
    first = np.where(tiles, [175, 82, 19], [145, 215, 242]).astype(np.uint8)
    first[(x - 58) ** 2 + (y - 59) ** 2 < 24**2] = [78, 86, 239]
    first[(x - 58) ** 2 + (y - 59) ** 2 < 16**2] = [55, 40, 30]
    t = np.linspace(0.0, 1.0, 81)
    sweep = np.sin(np.pi * t) ** 2
    angle = (0.195 if kind == "wide" else 0.32) * sweep
    c, s = np.cos(angle), np.sin(angle)
    cam = np.tile(np.eye(4), (len(t), 1, 1))
    cam[:, 0, 0] = cam[:, 2, 2] = c
    cam[:, 0, 2], cam[:, 2, 0] = s, -s
    if kind == "synthetic":
        # Look down world +Y with world +Z up, camera +Y down.
        mount = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]])
        cam[:, 0, 3] = 0.7 * sweep
        cam = mount @ cam
    elif kind in ("handheld", "wide"):
        cam[:, 0, 3] = (0.025 if kind == "wide" else 0.15) * s
        cam[:, 2, 3] = (0.025 if kind == "wide" else 0.15) * (c - 1)
    else:
        raise ValueError("Expected synthetic, handheld or wide demo")
    cam[-1] = cam[0]
    K = np.tile([[80.0, 0, 64.0], [0, 142.0, 64.0], [0, 0, 1.0]], (len(t), 1, 1))
    if kind == "wide":
        return chart(), cam, np.diag([640 / 128, 360 / 128, 1.0]) @ K
    return first, cam, K


def predict(first, cam, K, scene="auto", workers=1):
    """Return a uint8 BGR stack with the supplied image at index zero."""
    first = np.asarray(first)
    cam = np.asarray(cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if first.shape not in ((128, 128, 3), (360, 640, 3)) or first.dtype != np.uint8:
        raise ValueError("Expected 128 × 128 or 640 × 360 uint8 BGR input")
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
        import parallax_v2

        output = np.empty((len(cam), *first.shape), dtype=np.uint8)
        for i, frame in enumerate(parallax_v2.predict(first, cam, K)):
            output[i] = frame
        return output
    if scene != "outdoor":
        raise ValueError("Unknown scene. Choose auto, handheld or outdoor")
    if first.shape != (128, 128, 3):
        raise ValueError(
            "FastSyn requires 128 × 128. Use --scene handheld for wide inputs."
        )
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
        "--demo",
        nargs="?",
        choices=["synthetic", "handheld", "wide"],
        const="synthetic",
    )
    parser.add_argument(
        "--scene", choices=["auto", "handheld", "outdoor"], default="auto"
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 7), default=1, help="FastSyn threads"
    )
    parser.add_argument("--output", type=Path, default=Path("prediction.npy"))
    args = parser.parse_args()
    if args.output.suffix not in (".npy", ".mp4"):
        parser.error("--output must end in .npy or .mp4")
    if args.demo:
        values = demo(args.demo)
    else:
        with np.load(args.input, allow_pickle=False) as data:
            values = data["first"], data["cam"], data["K"]
    frames = predict(*values, scene=args.scene, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".mp4":
        import cv2

        shape = frames.shape[2], frames.shape[1]
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, shape
        )
        if not writer.isOpened():
            raise RuntimeError(
                "OpenCV could not encode MP4. Choose an .npy output instead."
            )
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
    else:
        np.save(args.output, frames, allow_pickle=False)
    print(args.output, frames.shape, frames.dtype)


if __name__ == "__main__":
    main()

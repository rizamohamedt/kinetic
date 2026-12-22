"""Encode 128-square target and projection side by side, with equal frame durations."""

from pathlib import Path
import argparse, csv, concurrent.futures
import subprocess
import hashlib
import os
import cv2
import numpy as np
import download, methods, prepare


def encode(truth, cam, k, dst, expected=None):
    predicted = methods.sprint(truth[0].copy(), cam, k)
    if expected is not None and hashlib.sha256(predicted).hexdigest() != expected:
        raise ValueError("Prediction digest mismatch for " + dst.stem)
    pair = np.concatenate((truth, predicted), axis=2)
    assert pair.shape == (81, 128, 256, 3)
    tmp = dst.with_suffix(".partial.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "256x128",
            "-r",
            "15",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            "-an",
            "-y",
            str(tmp),
        ],
        input=pair.tobytes(),
        check=True,
    )
    cap = cv2.VideoCapture(str(tmp), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        count = 0
        while True:
            valid, frame = cap.read()
            if not valid:
                break
            assert frame.shape == (128, 256, 3)
            count += 1
        assert count == 81
    finally:
        cap.release()
    os.replace(tmp, dst)
    return dst.stem


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("movies"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    s, r, _ = download.files()

    def render(row):
        f = args.raw / row[0]
        d = prepare.load(f)
        return encode(d["rgb"], d["cam"], d["K"], args.out / (f.stem + ".mp4"))

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for name in pool.map(render, s + r):
            print(name, flush=True)

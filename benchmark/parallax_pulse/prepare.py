from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .planes import planes

cv2.setNumThreads(1)


def proc(job):
    i, k = job
    z = np.load("clean80/" + k + ".npz")
    x = np.load("patches/" + k + ".npy", mmap_mode="r")
    with np.load(f"post{i % 4}.npz") as w:
        gain = np.tanh(np.maximum(x[..., :18] @ w["w"] + w["b"], 0) @ w["out"] + w["c"])
    base = x[..., 26] + 0.77 * (gain * x[..., 18:26]).sum(-1)
    frames = np.rint(base * 255).clip(0, 255).astype("uint8")
    intr = np.load("combo/" + k + ".npz")["intr"]
    start = cv2.cvtColor(z["rgb"][0], cv2.COLOR_BGR2GRAY)
    data = []
    for j, (f, feats, d) in enumerate(
        planes(start, z["cam"], intr, range(1, 81, 3), frames)
    ):
        if feats is None:
            continue
        data.append(
            np.dstack((feats, d, f.astype("f") / 255, x[j, ..., 27])).astype("float16")
        )
    np.save("prismdata/" + k + ".npy", np.stack(data))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(proc, enumerate(Path("train80.txt").read_text().split())))

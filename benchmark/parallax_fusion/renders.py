from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .model import compose, reg
from .model import motion as predict

cv2.setNumThreads(1)
keys = Path("train80.txt").read_text().split()
import warnings


def aligned(i):
    z = np.load("clean80/" + keys[i] + ".npz")
    cam = z["cam"]
    k = z["K"]
    ys = []
    for m in range(4):
        with np.load(
            "models/test{}_{}_{}.npz".format(m, i % 4, "reg" if m == 2 else "photo")
        ) as w:
            ys.append(reg(cam, w, m < 2))
    y = np.einsum("i,ijk->jk", [0.35, 0.35, 0.2, 0.1], ys)
    intr = compose(cam, k, y, 0.9, 0.3)
    return z["rgb"], cam, k, intr


def run(i):
    warnings.simplefilter("error", RuntimeWarning)
    a, c, _k, intr = aligned(i)

    out = np.stack(list(predict(a[0].copy(), c, intr)))
    np.savez("combo/" + keys[i] + ".npz", frames=out, intr=intr)


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(run, range(len(keys))))

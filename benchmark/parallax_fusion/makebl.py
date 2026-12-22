from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .layers import layers

cv2.setNumThreads(1)


def prep(key):
    z = np.load("clean80/" + key + ".npz")
    d = np.load("combo/" + key + ".npz")
    rgb = z["rgb"]
    a = d["frames"]
    lum = np.array([0.114, 0.587, 0.299], np.float32)
    records = []
    for i, (frame, x, y) in enumerate(layers(rgb[0], z["cam"], d["intr"], a)):
        if i % 3 == 1 and x is not None:
            records.append(
                np.concatenate(
                    [
                        x,
                        (y * lum[:, None]).sum(2),
                        (frame @ lum)[:, :, None] / 255,
                        (rgb[i] @ lum)[:, :, None] / 255,
                    ],
                    2,
                )
            )
    np.save("patches/" + key + ".npy", np.stack(records))


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(prep, Path("train80.txt").read_text().split()))

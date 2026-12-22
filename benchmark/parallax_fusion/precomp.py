from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.parallax_align.model import features
from benchmark.parallax_align.train import make
from benchmark.parallax_v2.parallax_v2 import corrected_path


def proc(key):
    cv2.setNumThreads(1)
    data = np.load("clean80/" + key + ".npz")
    r = make((Path("clean80"), key))
    cam = data["cam"]
    k = data["K"][0]
    k[:2, 2] -= 0.5
    c = corrected_path(cam)
    a, j = r[:, :2].astype(int).T
    x, s = features(cam, a, j)
    t = np.einsum("ij,ijk->ik", c[j, :3, 3] - c[a, :3, 3], c[a, :3, :3])
    rot = c[a, :3, :3].transpose(0, 2, 1) @ c[j, :3, :3]
    rgb = data["rgb"]
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in rgb])
    m = np.eye(3) * (1 - 0.8 * t[:, 2, None, None])
    m[:, :, 2] += 0.8 * t
    H = k @ m @ rot @ np.linalg.inv(k)
    pix = np.stack(
        [
            cv2.warpPerspective(gray[i], h, (128, 128), flags=17, borderMode=1)
            for i, h in zip(a, H)
        ]
    )
    z = cam[:, :3, :3]
    u = z[0].T @ z
    d = (cam[:, :3, 3] - cam[0, :3, 3]) @ z[0]
    poses = np.column_stack((u[:, :2, 2], d, u[:, 1, 0])) * [75, 134, 75, 134, 64, 64]
    return r, x, s, pix, gray[j], poses


if __name__ == "__main__":
    keys = Path("train80.txt").read_text().split()
    with ProcessPoolExecutor(8) as pool:
        for i, (k, (r, x, s, p, t, poses)) in enumerate(
            zip(keys, pool.map(proc, keys))
        ):
            np.savez("pcache/" + k + ".npz", r=r, x=x, s=s, p=p, t=t, poses=poses)
            if i % 10 == 9:
                print(i, flush=True)

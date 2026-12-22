"""Merge seed checkpoints in the current training directory."""

import shutil
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    weights = {}
    for m in range(4):
        nets = []
        for i in range(4):
            with np.load(f"final{m}_{i}.npz") as z:
                nets.append(dict(z))
        for l in range(6):
            weights[f"m{m}_{l}"] = np.stack([n[str(l)] for n in nets])
    np.savez_compressed("camera.npz", **weights)
    shutil.copyfile(Path("post-1.npz"), "post.npz")

import shutil

import numpy as np

if __name__ == "__main__":
    weights = {}
    for m in range(4):
        nets = []
        for i in range(5 if m < 2 else 4):
            with np.load(f"family{m}_{i}.npz") as z:
                nets.append(dict(z))
        for l, k in enumerate(sorted(nets[0], key=int)):
            weights[f"m{m}_{l}"] = np.stack([n[k] for n in nets])
    np.savez_compressed("pulse.npz", **weights)
    shutil.copyfile("prism-1.npz", "detail.npz")

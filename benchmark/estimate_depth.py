"""Optional experiment. Frozen Depth Anything V2 via Transformers. CPU only."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation
from functools import lru_cache

REVS = {
    "Indoor": "8078d68a9c75a972131914f6afd0c1723be0da7f",
    "Outdoor": "fd2c22027eaf20374204f14099b8341e1925ad39",
}
torch.set_num_threads(4)
cv2.setNumThreads(1)


@lru_cache(maxsize=2)
def net(kind, folder):
    return AutoModelForDepthEstimation.from_pretrained(
        folder / kind, local_files_only=True, use_safetensors=True
    ).eval()


@torch.inference_mode()
def estimate(first, sim, folder):
    # Restore the source aspect using only the 128x128 input.
    image = (
        cv2.resize(first, (518, 294), interpolation=cv2.INTER_CUBIC)[:, :, ::-1].astype(
            "float32"
        )
        / 255.0
    )
    image = (image - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    t = torch.from_numpy(image.transpose((2, 0, 1)).copy()).unsqueeze(0)
    module = net("Outdoor" if sim else "Indoor", folder)
    z = module(pixel_values=t).predicted_depth[0].numpy()
    assert np.isfinite(z).all()
    return cv2.resize(z, (128, 128), interpolation=cv2.INTER_AREA)


def download(folder):
    import subprocess

    for name, revision in REVS.items():
        root = (
            "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-"
            + name
            + "-Small-hf/resolve/"
            + revision
            + "/"
        )
        dest = folder / name
        dest.mkdir(exist_ok=True, parents=True)
        for file in ["config.json", "model.safetensors"]:
            path = dest / file
            if path.exists():
                continue
            tmp = path.with_suffix(".partial")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "4", root + file, "-o", str(tmp)],
                check=True,
            )
            tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=Path("depth"), nargs="?")
    download(p.parse_args().folder)

"""Fit on 12 original development clips plus a deterministic 32-clip calibration subset."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import ROOT, bands


def train(cache):
    torch.manual_seed(15)
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    records = []
    with (ROOT.parent / "parallax_v2/scores/clips.csv").open() as stream:
        keys = [r["clip"] for r in csv.DictReader(stream) if int(r["development"])]
    assert len(keys) == 12
    with (ROOT.parent / "parallax_v2/scores/clips.csv").open() as stream:
        outside = [
            r["clip"] for r in csv.DictReader(stream) if not int(r["development"])
        ]
    keys.extend(np.random.default_rng(1909).choice(outside, 32, replace=False).tolist())
    assert len(set(keys)) == 44
    lum = np.array([0.114, 0.587, 0.299], np.float32)
    for key in keys:
        with np.load(cache / (key + ".npz")) as data:
            rgb = data["rgb"]
            for i, (frame, f, d) in enumerate(bands(rgb[0], data["cam"], data["K"])):
                if i % 2 == 1 and f is not None:
                    records.append(
                        np.concatenate(
                            [
                                f,
                                (d * lum[:, None]).sum(2),
                                ((frame @ lum) / 255)[:, :, None],
                                ((rgb[i] @ lum) / 255)[:, :, None],
                            ],
                            2,
                        )
                    )
    samples = torch.from_numpy(np.stack(records))
    del records
    layer = torch.nn.Linear(11, 20)
    head = torch.nn.Linear(20, 5)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.Adam([*layer.parameters(), *head.parameters()], lr=0.006)
    k = torch.tensor(cv2.getGaussianKernel(11, 1.5), dtype=torch.float32)
    kernel = (k @ k.T)[None, None]
    for step in range(1900):
        idx = torch.randint(len(samples), (20,))
        x, y = torch.randint(96, (2,)).tolist()
        batch = samples[idx, x : x + 32, y : y + 32]
        gain = head(layer(batch[..., :11]).relu()).tanh()
        a = batch[..., 16] + (batch[..., 11:16] * gain).sum(-1)
        b = batch[..., 17]
        moments = torch.stack([a, b, a * a, b * b, a * b])
        u, v, p, q, r = torch.nn.functional.conv2d(
            moments.flatten(0, 1)[:, None], kernel
        ).reshape(5, 20, 22, 22)
        score = (
            (2 * u * v + 0.0001)
            * (2 * (r - u * v) + 0.0009)
            / ((u * u + v * v + 0.0001) * (p + q - u * u - v * v + 0.0009))
        )
        loss = (
            1 - score.mean() + 1.3 * ((a - b) ** 2).mean() + 0.0005 * (gain**2).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    def array(t):
        return t.detach().numpy().T

    np.savez(
        ROOT / "motion.npz",
        w=array(layer.weight),
        b=array(layer.bias),
        out=array(head.weight),
        c=array(head.bias),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]))

"""Fit on the twelve pre-existing real development clips only."""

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
    lum = np.array([0.114, 0.587, 0.299], np.float32)
    for key in keys:
        with np.load(cache / (key + ".npz")) as data:
            rgb = data["rgb"]
            for i, (frame, f, d) in enumerate(bands(rgb[0], data["cam"], data["K"])):
                if i:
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
    layer = torch.nn.Linear(6, 16)
    head = torch.nn.Linear(16, 3)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.Adam([*layer.parameters(), *head.parameters()], lr=0.012)
    k = torch.tensor(cv2.getGaussianKernel(11, 1.5), dtype=torch.float32)
    kernel = (k @ k.T)[None, None]
    for step in range(700):
        batch = samples[torch.randint(len(samples), (20,))]
        x, y = torch.randint(96, (2,)).tolist()
        batch = batch[:, x : x + 32, y : y + 32]
        gain = head(layer(batch[..., :6]).relu()).tanh()
        a = batch[..., 9] + (batch[..., 6:9] * gain).sum(-1)
        b = batch[..., 10]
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
            1 - score.mean() + 0.65 * ((a - b) ** 2).mean() + 0.0005 * (gain**2).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    def array(t):
        return t.detach().numpy().T

    np.savez(
        ROOT / "gains.npz",
        w=array(layer.weight),
        b=array(layer.bias),
        out=array(head.weight),
        c=array(head.bias),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]))

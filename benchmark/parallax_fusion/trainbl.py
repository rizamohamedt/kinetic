from pathlib import Path

import cv2
import numpy as np
import torch

torch.set_num_threads(5)
cv2.setNumThreads(1)


def train(samples, steps, seed):
    torch.manual_seed(seed)
    layer = torch.nn.Linear(18, 32)
    head = torch.nn.Linear(32, 8)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW([*layer.parameters(), *head.parameters()], lr=0.006)
    k = torch.tensor(cv2.getGaussianKernel(11, 1.5), dtype=torch.float32)
    kernel = (k @ k.T)[None, None]
    for step in range(steps):
        idx = torch.randint(len(samples), (24,))
        x, y = torch.randint(97, (2,)).tolist()
        batch = samples[idx, x : x + 32, y : y + 32]
        gain = head(layer(batch[..., :18]).relu()).tanh()
        a = batch[..., 26] + (batch[..., 18:26] * gain).sum(-1)
        b = batch[..., 27]
        moments = torch.stack([a, b, a * a, b * b, a * b])
        u, v, p, q, r = torch.nn.functional.conv2d(
            moments.flatten(0, 1)[:, None], kernel
        ).reshape(5, 24, 22, 22)
        score = (
            (2 * u * v + 0.0001)
            * (2 * (r - u * v) + 0.0009)
            / ((u * u + v * v + 0.0001) * (p + q - u * u - v * v + 0.0009))
        )
        loss = (
            1 - score.mean() + 0.65 * ((a - b) ** 2).mean() + 0.00035 * (gain**2).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [
        v.detach().numpy().T for v in (layer.weight, layer.bias, head.weight, head.bias)
    ]


if __name__ == "__main__":
    keys = Path("train80.txt").read_text().split()
    samples = torch.from_numpy(
        np.concatenate([np.load("patches/" + k + ".npy", mmap_mode="r") for k in keys])
    )
    for fold in [0, 1, 2, 3, -1]:
        inds = np.concatenate(
            [
                np.full(len(np.load("patches/" + k + ".npy", mmap_mode="r")), i % 4)
                for i, k in enumerate(keys)
            ]
        )
        d = samples[inds != fold] if fold >= 0 else samples
        w = train(d, 1700, 5 + fold)
        np.savez(f"post{fold}.npz", **dict(zip(["w", "b", "out", "c"], w)))
        print(fold, flush=True)

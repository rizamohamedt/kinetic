import sys
from pathlib import Path

import cv2
import numpy as np
import torch as t
from torch.nn.functional import conv2d, grid_sample

t.set_num_threads(2)
cv2.setNumThreads(1)
keys = Path("train80.txt").read_text().split()


def get():
    vals = []
    for i, key in enumerate(keys):
        z = np.load("pcache/" + key + ".npz")
        r = z["r"]
        h = r[:, 4:].reshape(-1, 2, 3)
        y = np.column_stack(
            (h @ [63.5, 63.5, 1] - 63.5, (h[:, :, :2] - np.eye(2)).reshape(-1, 4) * 38)
        )
        w = (
            np.clip((r[:, 3] - r[:, 2]) * 14 + 0.12, 0.12, 1)
            * np.clip(r[:, 3] * 2, 0, 1)
            * np.where(r[:, 0] == 0, 2.0, 1.0)
        )
        vals.append((z["x"], y, w, np.full(len(y), i), r[:, 0], z["p"], z["t"]))
    return *[np.concatenate(v) for v in zip(*vals)], z["s"]


def train(fold, seed, config):
    t.manual_seed(seed)
    tr = I % 4 != fold

    pick = np.where(tr)[0]
    sel = np.arange(X.shape[1])[: config.get("dim", 93)]
    x = t.tensor(X[:, sel])
    y = t.tensor(Y, dtype=t.float32)
    w = t.tensor(W, dtype=t.float32)
    xs = t.tensor(S[sel])
    ys = t.tensor([-1.0, 1, 1, -1, -1, 1])
    v = t.tensor([1.0, -1, 1, -1, 1, -1, 1, -1] * 11 + [1] * 5)[sel]
    vy = t.tensor([1.0, -1, 1, -1, -1, 1])
    n = config.get("width", 48)
    net = t.nn.Sequential(
        t.nn.Linear(x.shape[1], n),
        t.nn.SiLU(),
        t.nn.Linear(n, n),
        t.nn.SiLU(),
        t.nn.Linear(n, 6),
    )
    opt = t.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.05)

    def forward(z):
        p = (net(z) + net(z * xs) * ys) * 0.5
        if config.get("flip", False):
            p = (p + (net(z * v) + net(z * xs * v) * ys) * 0.5 * vy) * 0.5
        return p

    idx = t.tensor(pick)

    def step(loss):
        opt.zero_grad()
        loss.backward()
        opt.step()

    for i in range(config.get("steps", 1000)):
        ids = idx[t.randint(len(idx), (256,))]
        z = x[ids]
        p = forward(z)
        err = ((p - y[ids]) ** 2).sum(1)
        step(
            (
                ((0.35 + err).sqrt() - 0.59) * w[ids]
                + config.get("reg", 0.02) * (p * p).sum(1)
            ).mean()
        )
    if config.get("photo", 0):
        trainphotos(net, forward, idx, x, y, w, step, opt, config)
    return net


def trainphotos(net, forward, idx, x, y, w, step, opt, config):
    opt.param_groups[0]["lr"] = 0.0009
    k = t.tensor(cv2.getGaussianKernel(11, 1.5), dtype=t.float32)
    kernel = (k @ k.T)[None, None]
    batch = 48
    side = 20
    grid = t.stack(
        t.meshgrid(t.arange(side), t.arange(side), indexing="xy"), -1
    ).float()
    first = t.tensor(np.intersect1d(idx.numpy(), np.where(A == 0)[0]))
    for it in range(config["photo"]):
        ids = t.cat(
            [
                idx[t.randint(len(idx), (batch // 2,))],
                first[t.randint(len(first), (batch // 2,))],
            ]
        )
        p = forward(x[ids])
        g = grid + t.randint(129 - side, (batch, 1, 1, 2))
        ix = ids[:, None, None]
        gy = g[..., 1].long()
        gx = g[..., 0].long()
        target = tt[ix, gy, gx].float() / 255
        uv = (
            g
            + p[:, None, None, :2]
            + t.einsum("bij,bxyj->bxyi", p[:, 2:].reshape(-1, 2, 2), (g - 63.5) / 38)
        )
        a = (
            grid_sample(
                pp[ids, None].float(),
                uv / 63.5 - 1,
                align_corners=True,
                padding_mode="border",
            )[:, 0]
            / 255
        )
        b = target
        u, v, l, m, r = conv2d(
            t.stack([a, b, a * a, b * b, a * b]).reshape(-1, 1, side, side), kernel
        ).reshape(5, batch, side - 10, side - 10)
        ss = (
            (2 * u * v + 0.0001)
            * (2 * (r - u * v) + 0.0009)
            / ((u * u + v * v + 0.0001) * (l + m - u * u - v * v + 0.0009))
        )
        step(
            1
            - ss.mean()
            + 0.00035 * (p * p).mean()
            + 0.003 * ((p - y[ids]).abs().mean(1) * w[ids]).mean()
        )


if __name__ == "__main__":
    X, Y, W, I, A, P, T, S = get()
    pp = t.from_numpy(P)
    tt = t.from_numpy(T)
    print("shape", X.shape, flush=True)

    for model, cfg in enumerate(
        [
            {"width": 48, "dim": 56, "flip": True, "photo": 900},
            {"width": 64, "dim": 93, "flip": True, "photo": 900},
            {"width": 96, "steps": 2000, "reg": 0.009},
            {"width": 48, "dim": 56, "photo": 900},
        ]
    ):
        if sys.argv[1] == "folds":
            t.set_num_threads(3)
            for fold in range(4):
                net = train(fold, fold, cfg)
                label = "reg" if model == 2 else "photo"
                np.savez(
                    f"models/test{model}_{fold}_{label}.npz",
                    **{
                        str(n): v.detach().numpy()
                        for n, v in enumerate(net.parameters())
                    },
                )
        elif model == int(sys.argv[1]):
            for seed in range(4):
                net = train(-1, seed, cfg)
                np.savez(
                    f"final{model}_{seed}.npz",
                    **{
                        str(n): v.detach().numpy()
                        for n, v in enumerate(net.parameters())
                    },
                )
                print(model, seed, flush=True)

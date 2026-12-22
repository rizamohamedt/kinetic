"""Generate training labels on the fitting split and learn the affine corrections."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import _ssim_gray
from benchmark.parallax_v2.parallax_v2 import corrected_path

from .model import ROOT, features
from .split import split


def make(job):
    cache, key = job
    cv2.setNumThreads(1)
    z = np.load(cache / (key + ".npz"))
    c = corrected_path(z["cam"])
    frames = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in z["rgb"]])
    k = z["K"][0].copy()
    k[:2, 2] -= 0.5
    rng = np.random.default_rng(int(key))
    records = []
    for a in [0, 2, 5, 9, 15, 25, 40, 55, 65, 72, 78]:
        t = (c[:, :3, 3] - c[a, :3, 3]) @ c[a, :3, :3]
        rot = c[a, :3, :3].T @ c[:, :3, :3]
        flow = (rot[:, :2, 2] + 0.8 * t[:, :2]) * np.diag(k)[:2]
        for j in range(1, 81) if a == 0 else rng.choice(81, 32, replace=False):
            if a == j or np.linalg.norm(flow[j]) > 42 or rot[j, 2, 2] < 0.75:
                continue
            M = (1 - 0.8 * t[j, 2]) * np.eye(3)
            M[:, 2] += 0.8 * t[j]
            H = k @ M @ rot[j] @ np.linalg.inv(k)
            img = cv2.warpPerspective(
                frames[a],
                H,
                (128, 128),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            ref = frames[j]
            base = _ssim_gray(img, ref)
            best = base
            W = np.eye(2, 3, dtype=np.float32)
            for kind in (cv2.MOTION_AFFINE, cv2.MOTION_TRANSLATION):
                v = np.eye(2, 3, dtype=np.float32)
                try:
                    cv2.findTransformECC(ref, img, v, kind, (3, 15, 0.0002), None, 3)
                except cv2.error:
                    continue
                if (
                    np.max(abs(v[:, :2] - np.eye(2))) > 0.12
                    or np.max(abs(v[:, 2])) > 14
                ):
                    continue
                score = _ssim_gray(
                    cv2.warpAffine(
                        img,
                        v,
                        (128, 128),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    ),
                    ref,
                )
                if score > best:
                    best, W = score, v
            records.append([a, j, base, best, *W.flatten()])
    return np.array(records)


def prepare(cache, cross=False):
    keys = [r["clip"] for r in split() if cross or r["development"] == "1"]
    with ProcessPoolExecutor(8) as pool:
        pairs = list(pool.map(make, [(cache, key) for key in keys]))
    samples = []
    for n, (key, r) in enumerate(zip(keys, pairs, strict=True)):
        z = np.load(cache / (key + ".npz"))
        a, j = r[:, :2].astype(int).T
        x, s = features(z["cam"], a, j)
        h = r[:, 4:].reshape(-1, 2, 3)
        y = np.column_stack(
            (h @ [63.5, 63.5, 1] - 63.5, (h[:, :, :2] - np.eye(2)).reshape(-1, 4) * 38)
        )
        w = np.clip((r[:, 3] - r[:, 2]) * 14 + 0.12, 0.12, 1) * np.clip(
            r[:, 3] * 2, 0, 1
        )
        samples.append((x, y, w, np.ones(len(x)) * n, a))
    return *[np.concatenate(y) for y in zip(*samples)], s


if __name__ == "__main__":
    import torch as t

    t.set_num_threads(3)
    cross = "--cross" in sys.argv[2:]
    X, Y, W, I, A, S = prepare(Path(sys.argv[1]), cross)
    print(X.shape, flush=True)

    def train(train_idx, seed, steps):
        t.manual_seed(seed)
        x, y, w = [t.tensor(v[train_idx], dtype=t.float32) for v in (X, Y, W)]
        xs = t.tensor(S)
        ys = t.tensor([-1.0, 1, 1, -1, -1, 1])
        net = t.nn.Sequential(
            t.nn.Linear(x.shape[1], 96),
            t.nn.SiLU(),
            t.nn.Linear(96, 64),
            t.nn.SiLU(),
            t.nn.Linear(64, 6),
        )
        opt = t.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.05)
        w = w * t.tensor(np.where(A[train_idx] == 0, 2.0, 1.0), dtype=t.float32)
        for i in range(steps):
            ids = t.randint(len(x), (384,))
            z = x[ids]
            p = (net(z) + net(z * xs) * ys) * 0.5
            err = ((p - y[ids]) ** 2).sum(1)
            loss = (
                ((0.35 + err).sqrt() - 0.59) * w[ids] + 0.009 * (p * p).sum(1)
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net

    for fold in range(4) if cross else [None]:
        mask = I % 4 != fold if cross else I >= 0
        nets = [train(mask, seed, 2000) for seed in range(5)]
        target = ROOT / f"cross{fold}.npz" if cross else ROOT / "align.npz"
        np.savez(
            target,
            **{
                str(layer): np.stack(
                    [list(net.parameters())[layer].detach().numpy() for net in nets]
                )
                for layer in range(6)
            },
        )

"""Recheck every Sprint pixel hash and frame score from the compact local cache."""

import argparse, csv, hashlib
from pathlib import Path
import concurrent.futures
import numpy as np
import cv2
import methods, metrics, prepare

HERE = Path(__file__).resolve().parent


def audit(job):
    cache, key, digest, truth = job
    with np.load(cache / "data" / (key + ".npz"), allow_pickle=False) as d:
        colors = d["rgb"]
        result = methods.sprint(colors[0].copy(), d["cam"], d["K"])
    if hashlib.sha256(result).hexdigest() != digest:
        raise ValueError("Output pixel mismatch on " + key)
    values = np.array(
        [
            (
                metrics._psnr(y, x),
                metrics._ssim_gray(
                    cv2.cvtColor(y, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(x, cv2.COLOR_BGR2GRAY),
                ),
            )
            for y, x in zip(colors, result, strict=True)
        ]
    )
    np.testing.assert_allclose(values, truth[:, :2], rtol=0, atol=1e-10)
    r = truth[np.isfinite(truth[:, 2]), 2]
    if key.isdigit():
        ref = np.load(cache / "returns" / (key + ".npy"), allow_pickle=False)
        assert len(r) == len(ref)
        v = [metrics._psnr(y, x) for y, x in zip(ref, result[-len(ref) :], strict=True)]
        np.testing.assert_allclose(v, r, rtol=0, atol=1e-10)
    else:
        assert len(r) == 0
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with (HERE / "scores" / "sprint_sha256.csv").open() as f:
        digests = {x["clip"]: x["sprint_sha256"] for x in csv.DictReader(f)}
    assert len(digests) == 360
    rows = {key: [] for key in digests}
    with (HERE / "scores" / "frame_metrics.csv").open() as f:
        for r in csv.DictReader(f):
            group = rows[r["clip"]]
            assert len(group) == int(r["frame0_based"])
            group.append(
                [
                    float(r["sprint_psnr"]),
                    float(r["sprint_ssim"]),
                    float(r["sprint_revisit_psnr"] or "nan"),
                ]
            )
    jobs = [
        (args.cache, key, digest, np.asarray(rows[key]))
        for key, digest in digests.items()
    ]
    assert all(t.shape == (81, 3) for _, _, _, t in jobs)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        matches = list(pool.map(audit, jobs))
        assert set(matches) == set(digests)
    print(
        "All Sprint outputs, 29,160 frame pairs and 164 revisit phases are identical."
    )


if __name__ == "__main__":
    main()

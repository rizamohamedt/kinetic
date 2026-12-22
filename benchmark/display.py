"""Secondary size sensitivity. Only predictions are enlarged to 640x360.

Generate 128-square frames from the 128-square first frame, then restore
the 16:9 aspect ratio with linear interpolation. Compare to fresh 640x360
area-downsampled original targets. Never use these scores as native 128.
"""

import argparse, concurrent.futures
from pathlib import Path
import csv
import cv2
import numpy as np
import methods, timing_pair, download, forecast, metrics, prepare, revisit


def evaluate(path, store):
    prepare.W, prepare.H = 640, 360
    large = prepare.load(path, camera_size=(128, 128))
    r = revisit.load(path) if path.suffix == ".mp4" else None
    # Decode the original first frame at 128 using exactly the main experiment's path.
    prepare.W, prepare.H = 128, 128
    if path.suffix == ".mp4":
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        if not cap.isOpened():
            cap = cv2.VideoCapture(str(path))
        try:
            first = prepare.down(cap.read()[1])
        finally:
            cap.release()
    else:
        import tarfile

        with tarfile.open(path, "r:") as ar:
            src = min(
                [
                    m
                    for m in ar.getmembers()
                    if m.isfile()
                    and m.name.lower().endswith((".jpg", ".jpeg", ".png"))
                    and any(x.startswith("rgb") for x in m.name.lower().split("/")[:-1])
                ],
                key=lambda m: m.name,
            )
            first = prepare.down(
                cv2.imdecode(
                    np.frombuffer(ar.extractfile(src).read(), np.uint8),
                    cv2.IMREAD_COLOR,
                )
            )
    cam = large["cam"]
    intrinsic = large["K"]
    geo = forecast.generate(first, cam, intrinsic)
    fast = forecast.rapid.predict(first, cam, intrinsic)
    sprint = methods.sprint(first, cam, intrinsic)
    values = []
    returns = []
    for j, (gt, analytical, rapid) in enumerate(
        zip(large["rgb"], geo, fast, strict=True)
    ):
        gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        preds = [
            cv2.resize(x, (640, 360), interpolation=cv2.INTER_LINEAR)
            for x in [first, rapid, analytical, sprint[j]]
        ]
        values.append(
            [
                [
                    metrics._psnr(gt, x),
                    metrics._ssim_gray(gray, cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)),
                ]
                for x in preds
            ]
        )
        if r is not None and j >= 81 - len(r):
            returns.append([metrics._psnr(r[j - 81], x) for x in preds])
    f = store / (path.stem + ".npz")
    with f.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(
            stream,
            values=values,
            returns=returns,
            sprint_sha256=timing_pair.digest(sprint),
        )
    f.with_suffix(".part").replace(f)
    return path.stem


def report(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    names = ["frozen", "rapid", "geometry", "sprint"]
    rows = []
    with open(out / "display_frames.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            ["clip", "frame"]
            + [n + "_" + k for n in names for k in ["psnr", "ssim"]]
            + [n + "_revisit_psnr" for n in names]
        )
        for f in sorted(folder.glob("*.npz")):
            with np.load(f) as data:
                vals, r = data["values"], data["returns"]
            assert vals.shape == (81, 4, 2)
            for i, row in enumerate(vals):
                w.writerow(
                    [
                        f.stem,
                        i,
                        *row.ravel(),
                        *(r[i - 81] if i >= 81 - len(r) else [""] * 3),
                    ]
                )
            rows.append((f.stem, vals, r))
    with open(out / "display_summary.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "split",
                "n",
                "method",
                "psnr",
                "ssim",
                "psnr_without_first",
                "ssim_without_first",
                "revisit_psnr",
            ]
        )
        for split in ["all", "real", "synthetic"]:
            sub = [
                row
                for row in rows
                if split == "all" or row[0].isdigit() == (split == "real")
            ]
            if not sub:
                continue
            for i, name in enumerate(names):

                def avg(v):
                    return round(float(np.mean([round(float(a), 4) for a in v])), 7)

                scores = [
                    avg(v[t:, i, k].mean() for _, v, r in sub)
                    for t in [0, 1]
                    for k in [0, 1]
                ]
                w.writerow(
                    [
                        split,
                        len(sub),
                        name,
                        *scores,
                        avg(r[:, i].mean() for _, v, r in sub)
                        if split == "real"
                        else "",
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    dest = a.out / "display"
    dest.mkdir(exist_ok=True, parents=True)
    s, r, _ = download.files()
    with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        tasks = [pool.submit(evaluate, a.raw / f[0], dest) for f in s + r]
        for i, f in enumerate(tasks):
            print(i + 1, f.result(), flush=True)
    report(dest, a.out)

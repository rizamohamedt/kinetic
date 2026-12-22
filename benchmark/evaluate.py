"""Evaluate exactly 81 native 128x128 frames per clip. No fitting."""

from pathlib import Path
import argparse, concurrent.futures, csv, hashlib
import cv2
import numpy as np
import download, forecast, metrics, prepare, revisit, methods


def score(d, clip, folder, reentry=None, z=None):
    truth = d["rgb"]
    guesses = methods.predictions(truth[0].copy(), d["cam"].copy(), d["K"].copy(), z)
    same = (np.max(abs(d["cam"] - d["cam"][0]), axis=(1, 2)) <= 1e-5) & (
        np.max(abs(d["K"] - d["K"][0]), axis=(1, 2)) <= 1e-5
    )
    assert forecast.is_sim(d["cam"]) == (not clip.isdigit())
    names = methods.METHODS if z is not None else methods.BASE
    allscores = []
    revisit_scores = []
    for j, (gt, frames) in enumerate(zip(truth, guesses, strict=True)):
        gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        assert all(x.shape == gt.shape and x.dtype == np.uint8 for x in frames)
        allscores.append(
            [
                (
                    metrics._psnr(gt, x),
                    metrics._ssim_gray(gray, cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)),
                )
                for x in frames
            ]
        )
        if reentry is not None and j >= len(truth) - len(reentry):
            revisit_scores.append(
                [metrics._psnr(reentry[j - len(truth)], x) for x in frames]
            )
    a = np.array(allscores)
    assert a.shape == (81, len(names), 2) and np.isfinite(a).all()
    assert np.allclose(a[0], (99, 1))
    assert clip.isdigit() == bool(revisit_scores)
    target = folder / (clip + ".npz")
    with open(target.with_suffix(".part"), "wb") as out:
        np.savez_compressed(
            out,
            values=a,
            n=d["n"],
            nc=d["nc"],
            same=same,
            names=names,
            revisit=np.array(revisit_scores),
        )
    target.with_suffix(".part").replace(target)


def write(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    syn, real, _ = download.files()
    dev = {Path(p[0]).stem for p in syn[:12] + real[:12]}
    # Track the actual first arrivals used in the handheld investigation as well.
    dev.update("021 089 095 050 087 045 079 248 046 053 234 166".split())
    clips = []
    names = None
    with (out / "frame_metrics.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        for p in sorted(folder.glob("*.npz")):
            with np.load(p) as d:
                if names is None:
                    names = list(d["names"])
                    w.writerow(
                        ["clip", "frame0_based", "initial_pose"]
                        + [
                            m + "_" + metric
                            for m in names
                            for metric in ["psnr", "ssim"]
                        ]
                        + [m + "_revisit_psnr" for m in names]
                    )
                assert names == list(d["names"])
                clip = p.stem
                a = d["values"]
                b = d["revisit"]
                same = d["same"]
                for j in range(len(a)):
                    w.writerow(
                        [clip, j, int(same[j])]
                        + list(a[j].ravel())
                        + (list(b[j - 81]) if j >= 81 - len(b) else [""] * len(names))
                    )
                row = dict(
                    clip=clip,
                    split="real" if clip.isdigit() else "synthetic",
                    development=int(clip in dev),
                    source_frames=int(d["n"]),
                    source_poses=int(d["nc"]),
                    initial_pose_count=int(same.sum()),
                    revisit_count=len(b),
                )
                for i, name in enumerate(names):
                    for label, values in [
                        ("", a),
                        ("_without_first", a[1:]),
                        ("_moving", a[~same]),
                    ]:
                        for mi, metric in enumerate(["psnr", "ssim"]):
                            row[name + "_" + metric + label] = round(
                                float(values[:, i, mi].mean()), 4
                            )
                    row[name + "_revisit_psnr"] = (
                        round(float(np.mean(b[:, i])), 4) if len(b) else ""
                    )
                clips.append(row)
    write(clips, out / "clips.csv")
    rows = []
    for part in ("all", "real", "synthetic", "outside_development"):
        subset = [
            x
            for x in clips
            if part in ("all", x["split"])
            or (part == "outside_development" and not x["development"])
        ]
        if not subset:
            continue
        for name in names:
            record = dict(split=part, n=len(subset), method=name)
            for col in [
                "ssim",
                "psnr",
                "ssim_without_first",
                "psnr_without_first",
                "ssim_moving",
                "psnr_moving",
                "revisit_psnr",
            ]:
                record[col] = (
                    round(float(np.mean([x[name + "_" + col] for x in subset])), 7)
                    if col != "revisit_psnr" or part == "real"
                    else ""
                )
            rows.append(record)
    write(rows, out / "summary.csv")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--depth",
        type=Path,
        help="Optional folder containing the two frozen estimators",
    )
    p.add_argument("--available", action="store_true", help="Allow partial testing")
    p.add_argument(
        "--save-inputs",
        action="store_true",
        help="Keep just the inputs to run speed.py",
    )
    args = p.parse_args()
    folder = args.out / "metrics"
    folder.mkdir(exist_ok=True, parents=True)
    if args.save_inputs:
        (args.out / "inputs").mkdir(exist_ok=True)
    syn, real, checks = download.files()
    src = syn + real
    if args.available:
        src = [r for r in src if (args.raw / r[0]).exists()]
    if not src:
        raise ValueError("No inputs")
    if args.depth:
        import estimate_depth

        for k in estimate_depth.REVS:
            estimate_depth.net(k, args.depth)

    def one(row):
        name, _, sha = row
        f = args.raw / name
        paths = [(f, sha)]
        if f.suffix == ".mp4":
            paths.append((f.with_suffix(".npz"), checks[f.stem + ".npz"]))
        for path, digest in paths:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(path)
        data = prepare.load(f)
        if args.save_inputs:
            np.savez(
                args.out / "inputs" / (f.stem + ".npz"),
                first=data["rgb"][0],
                cam=data["cam"],
                K=data["K"],
            )
        z = (
            estimate_depth.estimate(
                data["rgb"][0].copy(), forecast.is_sim(data["cam"]), args.depth
            )
            if args.depth
            else None
        )
        score(data, f.stem, folder, revisit.load(f) if f.suffix == ".mp4" else None, z)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(one, src), 1):
            if i % 10 == 0:
                print(i, "of", len(src), flush=True)
    if {p.stem for p in folder.glob("*.npz")} != {Path(row[0]).stem for row in src}:
        raise ValueError("Mismatched set of clips")
    for row in aggregate(folder, args.out):
        print(row)


if __name__ == "__main__":
    main()

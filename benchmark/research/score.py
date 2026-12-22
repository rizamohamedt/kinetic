"""Score FastSyn + Real3 on the complete 128 × 128 MemoBench cache or raw release."""

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.append(str(ROOT))
import download
import metrics
import prepare

import real3

DIGEST = "eeb234ded08351518aeee8992fc3d0a8030eb037e4e7f032079c385128859b5b"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compile_fastsyn(folder):
    """Rebuild the unchanged parent implementation outside the benchmark tree."""
    for filename in ("fastsyn.py", "fastsyn.cpp", "workers.h"):
        shutil.copyfile(ROOT / filename, folder / filename)
    script = folder / "fastsyn.py"
    subprocess.run([sys.executable, "-B", str(script)], check=True)
    spec = importlib.util.spec_from_file_location("research_fastsyn", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict(first, cam, k, fastsyn):
    # Same fixed camera-convention rule as ../forecast.py. No clip identifier,
    # ground truth, phase boundaries or benchmark scores enter this function.
    real = np.allclose(cam[0], np.eye(4), atol=0.1, rtol=0)
    if real:
        return np.stack(list(real3.predict(first, cam, k)))
    return fastsyn.predict(first, cam, k, workers=1)


def load(cache, raw, item, checks):
    filename, _, expected = item
    key = Path(filename).stem
    real = filename.endswith(".mp4")
    if cache is not None:
        with np.load(cache / "data" / (key + ".npz"), allow_pickle=False) as src:
            truth, cam, k = src["rgb"], src["cam"], src["K"]
        ret = (
            np.load(cache / "returns" / (key + ".npy"), allow_pickle=False)
            if real
            else None
        )
        return truth, cam, k, ret
    path = raw / filename
    if digest(path) != expected:
        raise ValueError("Unexpected raw file digest for " + filename)
    if real:
        import revisit

        camera_file = path.with_suffix(".npz")
        if digest(camera_file) != checks[camera_file.name]:
            raise ValueError("Unexpected camera file digest for " + filename)
        ret = revisit.load(path)
    else:
        ret = None
    data = prepare.load(path)
    return data["rgb"], data["cam"], data["K"], ret


def score(item, fastsyn, cache, raw, checks):
    key = Path(item[0]).stem
    truth, cam, k, ret = load(cache, raw, item, checks)
    if (
        truth.shape != (81, 128, 128, 3)
        or truth.dtype != np.uint8
        or cam.shape != (81, 4, 4)
        or k.shape != (81, 3, 3)
    ):
        raise ValueError("Unexpected input dimensions for " + key)
    if not np.isfinite(cam).all() or not np.isfinite(k).all():
        raise ValueError("Nonfinite camera for " + key)
    if (ret is not None) != bool(np.allclose(cam[0], np.eye(4), atol=0.1, rtol=0)):
        raise ValueError("Unexpected camera convention for " + key)
    if ret is not None and (
        ret.ndim != 4 or not 1 <= len(ret) < 81 or ret.shape[1:] != truth.shape[1:]
    ):
        raise ValueError("Malformed revisit data for " + key)
    output = predict(truth[0].copy(), cam.copy(), k.copy(), fastsyn)
    if (
        output.shape != truth.shape
        or output.dtype != np.uint8
        or not np.array_equal(output[0], truth[0])
    ):
        raise ValueError("Unexpected predictions for " + key)
    same = (np.max(abs(cam - cam[0]), axis=(1, 2)) <= 1e-5) & (
        np.max(abs(k - k[0]), axis=(1, 2)) <= 1e-5
    )
    records = []
    for i, (ref, frame) in enumerate(zip(truth, output, strict=True)):
        psnr = metrics._psnr(ref, frame)
        ssim = metrics._ssim_gray(
            cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
        )
        revisit_psnr = (
            metrics._psnr(ret[i - 81], frame)
            if ret is not None and i >= 81 - len(ret)
            else ""
        )
        records.append((key, i, int(same[i]), ssim, psnr, revisit_psnr))
    return key, hashlib.sha256(output).hexdigest(), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--cache", type=Path, help="Directory containing data/ and returns/"
    )
    origin.add_argument(
        "--raw",
        type=Path,
        help="Directory containing the downloaded MP4, NPZ and tar files",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("recomputed"))
    opts = parser.parse_args()
    if digest(HERE / "real3.py") != DIGEST:
        raise ValueError("Real3 source changed")
    if opts.workers < 1:
        parser.error("Choose one or more workers")
    if opts.out.resolve() == (ROOT / "scores").resolve():
        parser.error("Use a separate output directory")
    cv2.setNumThreads(1)
    if opts.raw is not None:
        # Initialize the independently sampled return phase before threading.
        __import__("revisit")
    syn, real, checks = download.files()
    entries = sorted(syn + real)
    development = {Path(v[0]).stem for v in syn[:12] + real[:12]}
    if len(entries) != 360 or len(development) != 24:
        raise ValueError("Unexpected release manifest")
    out = opts.out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fastsyn-") as temp:
        fastsyn = compile_fastsyn(Path(temp))

        def one(item):
            return score(item, fastsyn, opts.cache, opts.raw, checks)

        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=opts.workers) as pool,
            (out / "frame_metrics.csv").open("w", newline="") as f,
            (out / "outputs.csv").open("w", newline="") as g,
        ):
            per_frame = csv.writer(f)
            hashes = csv.writer(g)
            per_frame.writerow(
                ["clip", "frame0_based", "initial_pose", "ssim", "psnr", "revisit_psnr"]
            )
            hashes.writerow(["clip", "split", "development", "pixel_sha256"])
            for i, (key, sha, records) in enumerate(pool.map(one, entries), 1):
                per_frame.writerows(records)
                hashes.writerow(
                    [
                        key,
                        "real" if key.isdigit() else "synthetic",
                        int(key in development),
                        sha,
                    ]
                )
                if i % 40 == 0:
                    print(f"Scored {i} of {len(entries)} clips", flush=True)
    # Only after predicting and scoring all clips, compare parent methods.
    from verify_scores import summarize

    summarize(out, write=True)


if __name__ == "__main__":
    main()

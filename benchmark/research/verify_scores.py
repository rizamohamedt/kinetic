"""Verify the recorded frame scores and reductions with the Python standard library."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "scores"
METHODS = ("real3", "sprint", "five_plane", "frozen")
COLUMNS = (
    "ssim",
    "psnr",
    "ssim_without_first",
    "psnr_without_first",
    "ssim_moving",
    "psnr_moving",
    "revisit_psnr",
)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_csv(path, rows, write):
    if write:
        with path.open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        expected = [{k: str(v) for k, v in row.items()} for row in rows]
        require(read(path) == expected, "Reduction mismatch in " + path.name)


def reduce_frames(values):
    """Return clip means. Revisit rows use the separately sampled return phase."""
    result = []
    for subset in (values, values[1:], [x for x in values if not x[2]]):
        require(bool(subset), "Empty frame subset")
        result.extend(fmean(x[j] for x in subset) for j in (0, 1))
    returning = [x[3] for x in values if x[3] is not None]
    result.append(fmean(returning) if returning else None)
    return dict(zip(COLUMNS, result, strict=True))


def format_value(value):
    return "" if value is None else f"{value:.9f}"


def summarize(folder, write=False):
    output = read(folder / "outputs.csv")
    metadata = {r["clip"]: r for r in output}
    require(len(metadata) == len(output) == 360, "Expected 360 unique clips")
    parent_hash = {
        r["clip"]: r["sprint_sha256"] for r in read(PARENT / "sprint_sha256.csv")
    }
    require(metadata.keys() == parent_hash.keys(), "Release identifiers differ")
    records = {name: {k: [] for k in metadata} for name in METHODS}
    scored = read(folder / "frame_metrics.csv")
    baseline = read(PARENT / "frame_metrics.csv")
    require(len(scored) == len(baseline) == 29160, "Expected 29,160 frame scores")
    for row, base in zip(scored, baseline, strict=True):
        key = row["clip"]
        require(
            all(row[k] == base[k] for k in ("clip", "frame0_based", "initial_pose")),
            "Frame alignment error for " + key,
        )
        require(
            int(row["frame0_based"]) == len(records["real3"][key]),
            "Missing or reordered frame for " + key,
        )
        require(row["initial_pose"] in ("0", "1"), "Invalid pose flag")
        same = row["initial_pose"] == "1"
        for name in METHODS:
            src = row if name == "real3" else base
            prefix = "" if name == "real3" else name + "_"
            ssim = float(src[prefix + "ssim"])
            psnr = float(src[prefix + "psnr"])
            ret = src[prefix + "revisit_psnr"]
            require(
                bool(ret) == bool(base["sprint_revisit_psnr"]),
                "Return phase mismatch for " + key,
            )
            require(
                -1.001 <= ssim <= 1.001
                and 0 <= psnr <= 100
                and (not ret or 0 <= float(ret) <= 100),
                "Invalid score",
            )
            records[name][key].append((ssim, psnr, same, float(ret) if ret else None))
    clips = []
    values = {name: {} for name in METHODS}
    for key, meta in metadata.items():
        data = records["real3"][key]
        require(
            len(data) == 81 and data[0][:3] == (1.0, 99.0, True),
            "Invalid input frame for " + key,
        )
        require(
            meta["split"] == ("real" if key.isdigit() else "synthetic"), "Invalid split"
        )
        require(meta["development"] in ("0", "1"), "Invalid development flag")
        require(len(bytes.fromhex(meta["pixel_sha256"])) == 32, "Invalid SHA-256")
        returned = sum(x[3] is not None for x in data)
        require((returned > 0) == key.isdigit(), "Wrong return count")
        if not key.isdigit():
            require(
                meta["pixel_sha256"] == parent_hash[key],
                "FastSyn output mismatch for " + key,
            )
            require(
                data == records["sprint"][key],
                "FastSyn frame score mismatch for " + key,
            )
        stats = {
            "clip": key,
            "split": meta["split"],
            "development": meta["development"],
            "initial_pose_count": sum(x[2] for x in data),
            "revisit_count": returned,
        }
        for name in METHODS:
            result = reduce_frames(records[name][key])
            values[name][key] = result
            stats.update(
                {name + "_" + field: format_value(v) for field, v in result.items()}
            )
        clips.append(stats)
    check_csv(folder / "clips.csv", clips, write)
    subsets = (
        ("all", None, None, 360),
        ("real", "real", None, 164),
        ("synthetic", "synthetic", None, 196),
        ("real_development", "real", "1", 12),
        ("real_outside_development", "real", "0", 152),
        ("synthetic_development", "synthetic", "1", 12),
        ("synthetic_outside_development", "synthetic", "0", 184),
        ("outside_development", None, "0", 336),
    )
    rows = []
    for label, split, dev, n in subsets:
        keys = [
            k
            for k, m in metadata.items()
            if (split is None or m["split"] == split)
            and (dev is None or m["development"] == dev)
        ]
        require(len(keys) == n, "Unexpected count for " + label)
        for name in METHODS:
            row = {"split": label, "n": n, "method": name}
            for field in COLUMNS:
                if field == "revisit_psnr" and split != "real":
                    row[field] = ""
                else:
                    row[field] = format_value(
                        fmean(values[name][k][field] for k in keys)
                    )
            rows.append(row)
            if name == "real3":
                print(label, n, row["ssim"], row["psnr"], row["revisit_psnr"])
    check_csv(folder / "summary.csv", rows, write)
    print(
        "Verified 360 clips and all 29,160 frames. All 196 FastSyn pixel hashes match Sprint."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=HERE / "scores")
    args = parser.parse_args()
    summarize(args.scores)


if __name__ == "__main__":
    main()

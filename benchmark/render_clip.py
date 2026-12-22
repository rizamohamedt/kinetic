"""Save an individual method's output as 81 zero-padded PNG images."""

import argparse
from pathlib import Path

import cv2
import download
import methods as predict
import prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip", help="For example 021 or Barnyard_001")
    p.add_argument("--method", choices=predict.BASE, default="sprint")
    p.add_argument(
        "--download", action="store_true", help="Get just the selected clip if missing"
    )
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("examples"))
    args = p.parse_args()
    syn, real, chks = download.files()
    sources = {Path(i[0]).stem: i for i in syn + real}
    if args.clip not in sources:
        p.error("Unknown clip")
    entry = sources[args.clip]
    if args.download:
        args.raw.mkdir(exist_ok=True, parents=True)
        if args.clip.isdigit():
            key = args.clip
            download.get(
                (
                    key + ".npz",
                    f"Real/{key}/raw/{key}_mapanything.npz",
                    chks[key + ".npz"],
                ),
                args.raw,
            )
        download.get(entry, args.raw)
    clip = prepare.load(args.raw / entry[0])
    n = predict.METHODS.index(args.method)
    out = args.out / args.method / args.clip / "frames"
    out.mkdir(parents=True, exist_ok=True)
    for i, candidates in enumerate(
        predict.predictions(clip["rgb"][0].copy(), clip["cam"], clip["K"])
    ):
        file = out / f"{i:05d}.png"
        if not cv2.imwrite(str(file), candidates[n]):
            raise OSError(file)
    print(out)


if __name__ == "__main__":
    main()

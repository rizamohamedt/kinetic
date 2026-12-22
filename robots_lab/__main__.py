"""Generate or verify robot episodes, or test the controllers without rendering."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import KINDS, generate, verify
from .capture import run


def sweep(first, count, out):
    if first < 0 or count < 1 or first + count > 2**53:
        raise ValueError("Invalid seed range")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in KINDS:
        for seed in range(first, first + count):
            try:
                summary = run(kind, seed)[-1]
                rows.append(
                    {
                        k: summary[k]
                        for k in ("kind", "seed", "frames", "success", "reason")
                    }
                    | summary["metrics"]
                )
            except Exception as exc:  # noqa: BLE001
                # Preserve even the attempts that could not be simulated.
                rows.append(
                    {"kind": kind, "seed": seed, "success": False, "reason": str(exc)}
                )
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    return {
        "first": first,
        "count_per_robot": count,
        "passed": {
            kind: sum(row["success"] for row in rows if row["kind"] == kind)
            for kind in KINDS
        },
        "attempted": len(rows),
        "output": str(out),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    a = commands.add_parser(
        "generate", help="Capture one episode including both cameras"
    )
    a.add_argument("kind", choices=[*KINDS, "so101", "so-101", "rover", "biped"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=Path, required=True)
    a = commands.add_parser("verify", help="Check a local HDF5 episode")
    a.add_argument("path", type=Path)
    a = commands.add_parser(
        "sweep", help="Test all three controllers without rendering"
    )
    a.add_argument("--first", type=int, default=10001)
    a.add_argument("--count", type=int, default=100)
    a.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    if args.command == "generate":
        report = generate(args.kind, args.seed, args.out)
    elif args.command == "verify":
        report = verify(args.path)
    else:
        report = sweep(args.first, args.count, args.csv)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

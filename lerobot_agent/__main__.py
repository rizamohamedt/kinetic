"""Convert locally recorded Franka Panda HDF5 episodes to LeRobot v3."""

import argparse
from pathlib import Path

from . import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", type=Path, nargs="+", help="HDF5 episodes in the desired order"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="New or empty dataset directory",
    )
    args = parser.parse_args()
    print(export(args.paths, args.output))


if __name__ == "__main__":
    main()

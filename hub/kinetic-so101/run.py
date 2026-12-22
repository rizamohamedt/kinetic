"""Offline SO-101 analytic video forecast. No weights or network calls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
# In the local recipe the source modules are in the benchmark tree. In an
# assembled model directory they are siblings of run.py.
if (HERE / 'projection.py').is_file():
    SOURCE = HERE
else:
    SOURCE = HERE.parent.parent / 'benchmark/pilots/robot_v2'
if not all((SOURCE / name).is_file() for name in ('original.py', 'projection.py')):
    raise ImportError('Place original.py and projection.py beside run.py')
sys.path.insert(0, str(SOURCE))
from original import HEIGHT, WIDTH, SIZE, resize
from projection import Forecaster


def demo_inputs():
    """Synthetic geometric fixture with a black arm and two blue regions."""
    image = np.full((HEIGHT, WIDTH, 3), (186, 185, 183), dtype=np.uint8)
    cv2.rectangle(image, (266, 400), (370, 537), (35, 50, 162), -1)
    cv2.rectangle(image, (274, 408), (362, 529), (56, 81, 183), -1)
    cv2.rectangle(image, (103, 315), (161, 378), (28, 99, 198), -1)
    cv2.rectangle(image, (103, 369), (161, 382), (13, 58, 134), -1)
    cv2.rectangle(image, (285, 0), (390, 105), (42, 45, 48), -1)
    cv2.rectangle(image, (250, 0), (370, 172), (29, 31, 34), -1)
    cv2.rectangle(image, (262, 135), (390, 226), (21, 23, 31), -1)
    cv2.rectangle(image, (300, 190), (378, 290), (28, 28, 31), -1)
    cv2.rectangle(image, (325, 284), (358, 353), (24, 24, 28), -1)
    cv2.rectangle(image, (376, 154), (492, 189), (24, 28, 37), -1)
    cv2.rectangle(image, (458, 120), (534, 195), (30, 34, 38), -1)
    cv2.circle(image, (310, 98), 27, (58, 63, 65), -1)
    cv2.circle(image, (310, 98), 12, (18, 22, 31), -1)
    # An illustrative sequence of position targets. No demonstration data.
    knots = np.array([
        [0, -4, 0, -2, 98, -3, 55],
        [28, 21, 36, -29, 98, 6, 55],
        [36, 21, 36, -29, 98, 6, 6],
        [51, 20, 19, -22, 98, 4, 6],
        [76, -4, 21, -24, 99, 2, 6],
        [88, -4, 33, -34, 99, 2, 6],
        [96, -4, 33, -34, 99, 2, 50],
        [119, -3, -6, 8, 99, 1, 55],
    ], dtype=float)
    actions = np.stack([np.interp(np.arange(120), knots[:, 0], col)
                        for col in knots[:, 1:].T], axis=1)
    return image, actions.astype(np.float32)


def load_request(path):
    if path.suffix.lower() != '.npz':
        raise ValueError('Input must be an .npz file')
    with np.load(path, allow_pickle=False) as payload:
        if not {'first_rgb', 'actions'}.issubset(payload.files):
            raise ValueError('Expected arrays first_rgb and actions')
        return payload['first_rgb'], payload['actions']


def forecast(first_rgb, actions, output):
    """Write one future image per command in time order using bounded RAM."""
    if first_rgb.shape != (HEIGHT, WIDTH, 3) or first_rgb.dtype != np.uint8:
        raise ValueError('first_rgb must have shape (600, 800, 3) and dtype uint8')
    if actions.ndim != 2 or actions.shape[1] != 6 or len(actions) < 1:
        raise ValueError('actions must have shape (T, 6) with T >= 1')
    if actions.dtype.kind not in 'iuf' or not np.isfinite(actions).all():
        raise ValueError('Use finite numeric commands')
    with np.errstate(over='ignore'):
        commands = actions.astype(np.float32, copy=False)
    if not np.isfinite(commands).all():
        raise ValueError('Commands exceed float32 range')
    output = Path(output)
    if output.suffix.lower() != '.npy':
        raise ValueError('Output must end in .npy')
    cv2.setNumThreads(1)
    try:
        model = Forecaster(np.ascontiguousarray(first_rgb))
    except (IndexError, ValueError) as exc:
        model = None
        print(f'Initial segmentation failed. Repeating frame zero. {exc}', file=sys.stderr)
    first = resize(first_rgb)
    shape = (len(commands), SIZE, SIZE, 3)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix='.so101-', delete=False) as stream:
        temp = Path(stream.name)
    try:
        stack = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=shape)
        try:
            for index, command in enumerate(commands):
                stack[index] = first if model is None else model.step(command)
            stack.flush()
        finally:
            del stack
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return {'path': str(output), 'shape': list(shape), 'dtype': 'uint8',
            'channels': 'RGB', 'fps': 30, 'fallback': model is None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument('--demo', action='store_true', help='Use built-in synthetic shapes and 120 commands')
    data.add_argument('--input', type=Path, help='NumPy archive containing first_rgb and actions')
    data.add_argument('request', type=Path, nargs='?', help='Positional equivalent of --input')
    parser.add_argument('--output', '--out', dest='out', type=Path, required=True, help='Destination .npy stack')
    args = parser.parse_args()
    try:
        rgb, commands = demo_inputs() if args.demo else load_request(args.input or args.request)
        print(json.dumps(forecast(rgb, commands, args.out)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

"""Full-episode causal prediction versus a repeated frame, on 40 real videos."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import cv2
import numpy as np
import pyarrow
from footage import MANIFEST, REPO, fetch, groups, video
from original import Forecaster as Original, resize
from projection import Forecaster

METHODS = ('repeat', 'arm', 'arm_cube', 'revised')
TOLERANCE = np.ones((3, 3), np.uint8)


def edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = cv2.Canny(gray, 50, 100, apertureSize=3, L2gradient=True)
    return mask, cv2.dilate(mask, TOLERANCE), cv2.countNonZero(mask)


def edge_f1(pred, ref):
    """Symmetric boundary F1, within 1 px in the Chebyshev metric."""
    p, pd, pn = pred
    r, rd, rn = ref
    if not pn or not rn:
        return float(pn == rn)
    precision = cv2.countNonZero(cv2.bitwise_and(p, rd)) / pn
    recall = cv2.countNonZero(cv2.bitwise_and(r, pd)) / rn
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def mse(prediction, target):
    return cv2.norm(prediction, target, cv2.NORM_L2SQR) / (target.size * 255**2)


def psnr(mse_value):
    return float(-10 * np.log10(mse_value))


def forecast(first, commands):
    """Materialize every prediction before a single target is passed to scoring."""
    outputs = {m: [] for m in METHODS}
    events = {'fallback': False, 'arm_cube': {}, 'revised': {}}
    try:
        old, new = Original(first), Forecaster(first)
    except (ValueError, IndexError) as exc:
        # Keep every trial. If initial segmentation cannot identify both
        # objects, all projections revert to persistence for this episode.
        events.update(fallback=True, reason=str(exc))
        first_small = resize(first)
        return {k: [first_small] * len(commands) for k in METHODS}, events
    for t, cmd in enumerate(commands, 1):
        arm, cube = old.step(cmd)
        outputs['repeat'].append(old.first)
        outputs['arm'].append(arm)
        outputs['arm_cube'].append(cube)
        outputs['revised'].append(new.step(cmd))
        for method, model in [('arm_cube', old), ('revised', new)]:
            if model.grasp is not None:
                events[method].setdefault('attach_frame', t)
            if model.released:
                events[method].setdefault('release_frame', t)
    return outputs, events


def episode(i, actions, read, writer):
    first = read()
    commands = actions[:-1]
    predictions, events = forecast(first, commands)
    n = len(commands)
    hashes = {m: sha256() for m in METHODS}
    measures = {m: np.zeros((n, 2)) for m in METHODS}
    target_hash = sha256()
    repeat_edges = edges(predictions['repeat'][0])
    for j in range(n):
        target = resize(read())
        target_hash.update(target)
        ref = edges(target)
        row = [i, j + 1]
        for method in METHODS:
            frame = predictions[method][j]
            hashes[method].update(frame)
            corners = repeat_edges if method == 'repeat' else edges(frame)
            a = mse(frame, target)
            b = edge_f1(corners, ref)
            measures[method][j] = a, b
            row.extend((f'{a:.12g}', f'{b:.12g}'))
        writer.writerow(row)
    result = {
        'episode': i,
        'scored': n,
        'first_native_rgb_sha256': sha256(first).hexdigest(),
        'commands_float32_le_sha256': sha256(commands).hexdigest(),
        'targets_128_rgb_sha256': target_hash.hexdigest(),
        'events': events,
        'scores': {},
    }
    for method in METHODS:
        error, f1 = measures[method].mean(axis=0)
        result['scores'][method] = {
            'mse': float(error), 'psnr_db': psnr(error), 'edge_f1': float(f1),
            'prediction_128_rgb_sha256': hashes[method].hexdigest(),
        }
    return result


def aggregate(episodes):
    n = np.array([e['scored'] for e in episodes])
    methods = {}
    for method in METHODS:
        def values(k):
            return np.array([e['scores'][method][k] for e in episodes])
        pooled_error = float(np.average(values('mse'), weights=n))
        methods[method] = {
            'macro_psnr_db': float(values('psnr_db').mean()),
            'macro_edge_f1': float(values('edge_f1').mean()),
            'pooled_mse': pooled_error,
            'pooled_psnr_db': psnr(pooled_error),
            'pooled_edge_f1': float(np.average(values('edge_f1'), weights=n)),
        }
        if method != 'repeat':
            for k in ('psnr_db', 'edge_f1'):
                repeat = np.array([e['scores']['repeat'][k] for e in episodes])
                difference = values(k) - repeat
                methods[method]['macro_delta_' + k] = float(difference.mean())
                methods[method]['episodes_beating_repeat_' + k] = int(sum(difference > 0))
    return methods


def run(cache, output_dir, download):
    cv2.setNumThreads(1)
    fetch(cache, download)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with (output_dir / 'frames.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['episode', 'frame'] + [f'{m}_{k}' for m in METHODS
                                                for k in ('mse', 'edge_f1')])
        for path, entries in groups(cache):
            with video(path) as read:
                for i, actions in entries:
                    results.append(episode(i, actions, read, writer))
                    if len(results) in [6, 10, 20, 30, 40]:
                        print(f"Completed {len(results)} episodes", flush=True)
    summary = {
        'source': REPO + '/tree/' + MANIFEST['revision'],
        'protocol': 'SO-101 fixed camera, 128x128 RGB, every frame after t=0',
        'episodes': results,
        'scored_frames': sum(e['scored'] for e in results),
        'development': aggregate(results[:6]),
        'unseen': aggregate(results[6:]),
        'all': aggregate(results),
        'software': {
            'python': platform.python_version(), 'opencv': cv2.__version__,
            'numpy': np.__version__, 'pyarrow': pyarrow.__version__,
            'ffmpeg': subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0],
        },
        'sha256': {p.name: sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(__file__).with_name('projection.py'),
            Path(__file__).with_name('original.py'), Path(__file__).with_name('footage.py'), Path(__file__).with_name('dataset.json'),
            output_dir / 'frames.csv')},
    }
    (output_dir / 'results.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    for split in ('development', 'unseen', 'all'):
        print(split, json.dumps(summary[split]['revised'], indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, required=True, help='Private dataset cache')
    cli.add_argument('--download', action='store_true', help='Fetch missing pinned data')
    cli.add_argument('--out', type=Path, required=True, help='Folder for numbers and digests')
    args = cli.parse_args()
    run(args.cache, args.out, args.download)

"""Run stock and conservative Panda commands on the same Kinetic trial seeds."""
from __future__ import annotations

import os
import sys

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from grip import plan, replay_inputs


def load(root):
    """Import a local Kinetic installation without modifying it."""
    global trials, engine
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    import trials
    from studio_engine import engine
    if (Path(trials.__file__).resolve() != root / 'trials.py'
            or Path(engine.__file__).resolve() != root / 'studio_engine/engine.py'):
        raise ValueError('Unexpected Kinetic code path')


def audit(m, n, scene, replay, arrays):
    """Independently integrate the same controls and check all 20 Hz records.

    Sample the actuator, contact normals and slide velocity at every physics
    step. Include exact capture-time contact evaluations in the maxima.
    """
    u = replay['controls']
    steps = (len(u) - 1) * n
    d = mj.MjData(m)
    d.qpos[:] = replay['initial_qpos']
    d.qvel[:] = replay['initial_qvel']
    d.ctrl[:] = u[0]
    ids = [m.body(x['name']).id for x in scene['objects']]
    fingers = {m.body(name).id: j for j, name in enumerate(engine.LINKS[-2:])}
    normal = np.zeros((steps, 2), np.float32)
    motor, speed = np.empty((2, steps, 2))
    j = 0
    for i in range(len(u)):
        if i:
            before = u[i - 1]
            diff = (u[i] - before) / n
            for k in range(1, n + 1):
                d.ctrl[:] = before + diff * k
                mj.mj_step(m, d)
                motor[j] = d.actuator_force[-2:]
                speed[j] = d.qvel[7:9]
                engine._contact_sensors(m, d, ids[0], ids[1], fingers, normal[j], None)
                j += 1
        mj.mj_forward(m, d)
        capture = np.zeros(2, np.float32)
        contact = engine._contact_sensors(m, d, ids[0], ids[1], fingers, capture, None)
        if not (np.array_equal(d.qpos[:9].astype('f4'), arrays['qpos'][i])
                and np.array_equal(d.xpos[ids].astype('f4'), arrays['objects'][i, :, :3])
                and np.array_equal(capture, arrays['force'][i])
                and contact == bool(arrays['goal_contact'][i])):
            raise RuntimeError(f'Independent physics replay diverged at sample {i}')
    lower, upper = m.actuator_forcerange[-2:].T
    if not np.isfinite(motor).all() or np.any((motor < lower) | (motor > upper)):
        raise RuntimeError('Jaw actuator outside force bounds')
    both = np.concatenate([normal, arrays['force']])
    return {
        'physics_steps': steps,
        'peak_actuator_N': float(np.max(np.abs(motor))),
        'peak_normal_N': float(np.max(both)),
        'peak_sum_normal_N': float(both.sum(axis=1).max()),
        'max_command_mm_s': float(1000 * np.abs(np.diff(u[:, 7:], axis=0)).max() * scene['fps']),
        'max_measured_slide_mm_s': float(1000 * np.abs(speed).max()),
        'min_slide_command_mm': float(1000 * u[:, 7:].min()),
        'max_slide_command_mm': float(1000 * u[:, 7:].max()),
        'replay_match': True,
    }


def evaluate(cfg, *, path=None, render=False):
    c = engine.normalize(cfg)
    scene = engine.describe(c)
    m, n = engine.build(c, scene, render)
    scene['physics_hz'] = n * c['fps']
    # Each run gets a new MjData. Both use the same model and success checks.
    stock, old = engine._rollout(m, n, c, scene, False)
    replay = replay_inputs(m, plan(m, scene))
    arrays, new = engine._rollout(m, n, c, scene, path is not None, replay=replay)
    if not (np.array_equal(stock['qpos'][0], arrays['qpos'][0])
            and np.array_equal(stock['objects'][0], arrays['objects'][0])):
        raise RuntimeError('Different initial conditions')
    row = {**cfg, 'stock_success': old['success'], 'stock_reason': old['reason'],
           'stock_max_lift_m': old['max_lift'], 'stock_duration_s': old['duration'],
           'stock_peak_force_N': old['peak_force']}
    row.update({k: v for k, v in new.items() if not isinstance(v, (dict, list))})
    row.update(audit(m, n, scene, replay, arrays))
    row['ctrl_sha256'] = sha256(replay['controls'].astype('<f8').tobytes()).hexdigest()
    if path is not None:
        scene['controller'] = 'conservative-grip-v1'
        engine._write_episode(path, m, scene, c, arrays, new, render)
    return row


def trial_job(pair):
    i, stress = pair
    return evaluate(trials.config(i, stress))


def summarize(rows):
    return {
        'attempts': len(rows),
        'stock_successes': sum(r['stock_success'] for r in rows),
        'new_successes': sum(r['success'] for r in rows),
        'improved': sum(r['success'] and not r['stock_success'] for r in rows),
        'regressed': sum(not r['success'] and r['stock_success'] for r in rows),
        'failure_seeds': [r['seed'] for r in rows if not r['success']],
        'stock_failures': dict(Counter(r['stock_reason'] for r in rows if not r['stock_success'])),
        'failures': dict(Counter(r['reason'] for r in rows if not r['success'])),
        'verified_replays': sum(r['replay_match'] for r in rows),
        'maxima': {key: max(r[key] for r in rows) for key in (
            'peak_actuator_N', 'peak_normal_N', 'peak_sum_normal_N',
            'max_command_mm_s', 'max_measured_slide_mm_s', 'goal_error')},
        'measured_slide_over_50_mm_s': sum(r['max_measured_slide_mm_s'] > 50 for r in rows),
    }


def sweep(root, suite, count, workers, out):
    load(root)
    out.mkdir(exist_ok=True, parents=True)
    report = {
        'mujoco': mj.__version__,
        'numpy': np.__version__,
        'command_model': '24 mm preload per finger, no mass or friction input',
        'sha256': {name: sha256((root / name).read_bytes()).hexdigest() for name in (
            'trials.py', 'studio_engine/engine.py', 'studio_engine/scene.py',
            'studio_engine/world.py', 'studio_engine/planner.py', 'studio_engine/panda/panda.xml')},
    }
    for name in ('grip.py', 'control_cli.py'):
        report['sha256'][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    names = ('stress', 'standard') if suite == 'both' else (suite,)
    with ProcessPoolExecutor(workers, initializer=load, initargs=(root,)) as pool:
        for name in names:
            rows = []
            path = out / (name + '.csv')
            with path.open('w', newline='') as f:
                jobs = [(i, name == 'stress') for i in range(count)]
                for record in pool.map(trial_job, jobs, chunksize=2):
                    if not rows:
                        w = csv.DictWriter(f, fieldnames=list(record), lineterminator='\n')
                        w.writeheader()
                    w.writerow(record)
                    rows.append(record)
                    if len(rows) % 100 == 0:
                        f.flush()
                        print(name, len(rows), sum(r['success'] for r in rows), flush=True)
            report[name] = summarize(rows)
            report['sha256'][path.name] = sha256(path.read_bytes()).hexdigest()
            print(name, report[name], flush=True)
            (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kinetic', type=Path, default=Path.cwd(), help='Directory containing trials.py')
    parser.add_argument('--suite', choices=['both', 'stress', 'standard'], default='both')
    parser.add_argument('--count', type=int, default=1000, help='First N seeds of each suite')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument('--out', type=Path, required=True, help='New results folder, or single episode .h5')
    parser.add_argument('--seed', type=int, help='Single trial, 100001 to 101000')
    parser.add_argument('--render', action='store_true', help='Add images to a single episode')
    args = parser.parse_args()
    root = args.kinetic.resolve()
    if args.out.resolve() == root / 'tests':
        parser.error('Choose a new directory to keep the original trial logs intact')
    if args.seed is None:
        if not 1 <= args.count <= 1000 or args.render:
            parser.error('Choose 1 to 1000 trials. Rendering requires --seed.')
        sweep(root, args.suite, args.count, args.workers, args.out)
    else:
        if not 100001 <= args.seed <= 101000 or args.suite == 'both' or args.out.suffix != '.h5':
            parser.error('Choose --suite stress or standard, --seed 100001..101000, --out example.h5')
        load(root)
        cfg = trials.config(args.seed - 100001, args.suite == 'stress')
        print(json.dumps(evaluate(cfg, path=args.out, render=args.render), indent=2))

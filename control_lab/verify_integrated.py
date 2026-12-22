"""Check Kinetic's public firm-grip API against every recorded overlay score."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import control_cli as cli

HERE = Path(__file__).resolve().parent


def one(item):
    suite, i, row = item
    config = cli.trials.config(i, suite == 'stress')
    result = cli.engine.simulate({**config, 'grip': 'firm'}, None, render=False)
    for field, value in result.items():
        if isinstance(value, (dict, list)):
            continue
        if row[field] != str(value):
            raise ValueError(f"{suite} {row['seed']}, {field}: {value}, archived {row[field]}")
    return int(result['success'])


def verify(root, results, workers, out):
    installed = root / 'control_lab/grip.py'
    if installed.read_bytes() != (HERE / 'grip.py').read_bytes():
        raise ValueError('Installed grip.py differs from the controller under test')
    report = {
        'api': "studio_engine.simulate({**config, 'grip': 'firm'}, None, render=False)",
        'engine_sha256': sha256((root / 'studio_engine/engine.py').read_bytes()).hexdigest(),
        'installed_grip_sha256': sha256(installed.read_bytes()).hexdigest(),
        'verification_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with ProcessPoolExecutor(workers, initializer=cli.load, initargs=(root,)) as pool:
        for name in ('stress', 'standard'):
            with (results / (name + '.csv')).open() as f:
                rows = list(csv.DictReader(f))
            if [int(r['seed']) for r in rows] != list(range(100001, 101001)):
                raise ValueError(f'Unexpected {name} cohort')
            jobs = [(name, i, r) for i, r in enumerate(rows)]
            passed = list(pool.map(one, jobs, chunksize=5))
            report[name] = {'matching_trials': len(passed), 'successes': sum(passed)}
            print(name, report[name], flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kinetic', type=Path, default=Path.cwd())
    p.add_argument('--results', type=Path, default=HERE / 'results')
    p.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    verify(args.kinetic.resolve(), args.results, args.workers, args.out)

"""Exploratory follow-up. Delay joint commands by one second, holding q0 initially."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
import benchmark as bench
from footage import fetch, groups, video
from projection import resize


def run(cache, out):
    fetch(cache, False)
    cv2.setNumThreads(1)
    rows = []
    delay = 30
    for file, group in groups(cache):
        with video(file) as read:
            for i, actions in group:
                indices = np.maximum(0, np.arange(len(actions) - 1) - delay)
                pred, _ = bench.forecast(read(), actions[indices])
                errors, f1 = [], []
                for arm in pred['arm']:
                    target = resize(read())
                    residual = (arm.astype(np.float64) - target) / 255
                    errors.append(np.mean(residual**2))
                    f1.append(bench.edge_f1(bench.edges(arm), bench.edges(target)))
                rows.append({'episode': i, 'scored': len(indices),
                             'mse': float(np.mean(errors)),
                             'psnr_db': bench.psnr(np.mean(errors)),
                             'edge_f1': float(np.mean(f1))})
    summary = {
        'method': 'arm with command index max(0, t-1-30), exploratory',
        'delay_frames': delay,
        'episodes': rows,
        'macro_psnr_db': float(np.mean([r['psnr_db'] for r in rows])),
        'macro_edge_f1': float(np.mean([r['edge_f1'] for r in rows])),
        'sha256_delay_script': sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'delay.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(summary['macro_psnr_db'], summary['macro_edge_f1'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    run(args.cache, args.out)

"""Compare ideal friction demand with recorded failures. No simulation inputs change."""
import collections
import csv
import json
import math
from pathlib import Path

HEIGHT_M = {'mug': 0.066, 'block': 0.048, 'cylinder': 0.060}


def explain(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for planner, force, seconds, outcome in [
        ('stock', 7.65, 0.90, 'stock_success'), ('overlay', 20.4, 1.50, 'success')]:
        counts = collections.Counter()
        failed = []
        for row in rows:
            mass, mu = float(row['mass']), float(row['friction'])
            height = 0.184 - 0.005 - HEIGHT_M[row['object']] / 2
            # Maximum positive second derivative of 10s^3 - 15s^4 + 6s^5.
            peak_acceleration = (10 / math.sqrt(3)) * height / seconds**2
            static = mass * 9.81 / (2 * mu)
            at_peak = mass * (9.81 + peak_acceleration) / (2 * mu)
            bucket = ('exceeds_static' if static > force else
                      'exceeds_at_peak_only' if at_peak > force else 'within_estimate')
            counts[bucket + '_trials'] += 1
            if row[outcome] == 'False':
                counts[bucket + '_failures'] += 1
                failed.append(int(row['seed']))
        result[planner] = {'counts': dict(counts), 'failures': len(failed)}
    return result


if __name__ == '__main__':
    path = Path(__file__).parent / 'results/stress.csv'
    print(json.dumps(explain(path), indent=2))

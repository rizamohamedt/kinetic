"""Recheck the saved benchmark, validation selection and real simulator replay."""

import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

from .. import mobile
from . import benchmark as b
from . import policy as p
from . import replay, sensitivity

RESULTS = b.HERE / "results"


def rows(path):
    with (RESULTS / path).open(newline="") as source:
        return list(csv.DictReader(source))


class RoverTests(unittest.TestCase):
    def test_split_and_selection(self):
        used = set()
        for start, count in [
            (p.TRAIN, 240),
            (p.VALID, 24),
            *[(v, p.COUNT) for v in p.TEST.values()],
        ]:
            group = set(range(start, start + count))
            self.assertTrue(group.isdisjoint(used))
            used.update(group)
        best = {}
        for seed in b.RUNS:
            log = rows(f"run{seed}/training.csv")
            ckpt = json.loads((RESULTS / f"run{seed}/checkpoint.json").read_text())
            self.assertEqual(int(log[-1]["train_episodes"]), 4800)
            winner = max(log, key=lambda r: float(r["validation_return"]))
            self.assertEqual(int(winner["update"]), ckpt["update"])
            best[f"ars{seed}"] = float(winner["validation_return"])
            self.assertEqual(ckpt["validation_return"], best[f"ars{seed}"])
        policies, chosen = b.load(RESULTS)
        self.assertEqual(chosen, max(best, key=best.get))
        rng = np.random.default_rng(int(chosen[3:]))
        np.testing.assert_equal(policies["initial"], rng.normal(0, 0.10, p.SIZE))
        w = policies[chosen]
        left, right = p.act(w, 0.4, 1, 0.3, -0.4)
        self.assertEqual((right, left), p.act(w, 0.4, -1, 0.3, 0.4))

    def test_summary_and_pairing(self):
        data = rows("episodes.csv")
        policies, chosen = b.load(RESULTS)
        self.assertEqual(
            b.summary(data, chosen), json.loads((RESULTS / "summary.json").read_text())
        )
        for subset, labels in [
            (data, policies),
            (rows("sensitivity.csv"), ["capped_" + chosen, "tuned_stock"]),
        ]:
            expected = {
                (task, seed, label)
                for task, start in p.TEST.items()
                for seed in range(start, start + p.COUNT)
                for label in labels
            }
            self.assertEqual(len(subset), len(expected))
            self.assertEqual(
                {(r["task"], int(r["seed"]), r["policy"]) for r in subset}, expected
            )
            for r in subset:
                self.assertLessEqual(float(r["peak_cmd_rad_s"]), 12)
                self.assertEqual(int(r["passed"]), all(int(r[key]) for key in b.MARKS))

    def test_feedback_matches_original(self):
        model, meta = p.scene(p.VALID)
        stock = mobile.rollout(model, meta)
        with patch.object(p, "act", sensitivity.feedback):
            same = p.rollout(model, meta, sensitivity.GRID[0])
        np.testing.assert_allclose(stock["achieved"], same["achieved"], atol=1e-6)
        sweep = rows("sweep.csv")
        self.assertEqual(len(sweep), len(sensitivity.GRID))
        self.assertEqual(
            max(sweep, key=lambda row: float(row["validation_return"]))["selected"], "1"
        )

    def test_replay(self):
        actual = replay.export(RESULTS)
        expected = json.loads((RESULTS / "replay.json").read_text())
        for task, seed in p.TEST.items():
            scene = actual["tasks"][task]
            self.assertEqual(scene["seed"], seed)
            for name in ("learned", "stock", "tuned"):
                trajectory = scene[name]
                saved = expected["tasks"][task][name]
                self.assertEqual(trajectory["checks"], saved["checks"])
                np.testing.assert_allclose(trajectory["xy"], saved["xy"], atol=1e-5)
                self.assertEqual(len(trajectory["xy"]), 6 * actual["fps"] + 1)

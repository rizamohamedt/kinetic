"""Offline checks of training, pairing, real physics replay and the published logs."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from . import study as s

RESULTS = Path(__file__).parent / "results"


def read(filename):
    with (RESULTS / filename).open(newline="") as f:
        return list(csv.DictReader(f))


class StudyTests(unittest.TestCase):
    def test_pairing_and_summary(self):
        train = read("demonstrations.csv")
        test = read("trials.csv")
        self.assertTrue(set(s.TRAIN).isdisjoint(s.TEST))
        self.assertEqual((len(s.TRAIN), len(s.TEST)), (100, 200))
        for rows, seeds, methods in (
            (train, s.TRAIN, s.SOURCES),
            (test, s.TEST, s.METHODS),
        ):
            self.assertEqual(
                [(int(r["seed"]), r["method"]) for r in rows],
                [(seed, name) for seed in seeds for name in methods],
            )
            for row in rows:
                checks = ["markers", "clearance", "docked", "stopped"]
                self.assertEqual(int(row["passed"]), all(int(row[k]) for k in checks))
                self.assertGreaterEqual(float(row["miss_m"]), 0)
        summary = s.summarize(train, test)
        self.assertEqual(summary, json.loads((RESULTS / "summary.json").read_text()))
        self.assertEqual(
            summary["training"]["passed_only"]["episodes"],
            summary["training"]["random_subset"]["episodes"],
        )

    def test_no_future_observations_or_braking_labels(self):
        model, meta = s.policy.scene(s.TRAIN.start, "hairpin")
        teacher = s.demonstrations(model, meta, s.tuned_gains())["tuned"]
        pairs = s.training_pairs(teacher)
        self.assertEqual(len(pairs), np.count_nonzero(teacher["phase"][:-1] < 3))
        self.assertLess(len(pairs), 120)
        np.testing.assert_allclose(
            pairs[:, 0],
            np.linalg.norm(
                teacher["target"][: len(pairs)] - teacher["achieved"][: len(pairs)],
                axis=1,
            )
            / s.DISTANCE_SCALE,
        )
        self.assertLessEqual(np.max(abs(pairs[:, 2:])), 12)
        clone = s.Clone([pairs])
        self.assertEqual(clone(0.5, -0.4, 0, 0), clone(0.5, 0.4, 0, 0)[::-1])
        # Reusing the exact actions in the same initial scene recovers the path.
        replay = s.replay(model, meta, teacher["action"][:-1])
        for key in ("achieved", "phase", "speed", "waypoint_error"):
            np.testing.assert_allclose(replay[key], teacher[key], atol=1e-9)

    def test_train_and_reproduce_one_unseen_layout(self):
        gains = s.tuned_gains()
        self.assertEqual(gains, (0.90, 5.0, 6.0, 8.0))
        logs, fixed, clones = s.train(gains)
        for label, flag in zip(
            s.CLONES, (None, "passed", "random_subset"), strict=True
        ):
            keep = [r for r in logs if not flag or r[flag]]
            self.assertEqual(len(clones[label].angle), sum(r["examples"] for r in keep))
            if label == "passed_only":
                self.assertTrue(all(r["passed"] for r in keep))
        seed = s.TEST.start
        model, meta = s.policy.scene(seed, "hairpin")
        runs = {"replay": s.replay(model, meta, fixed)}
        runs.update({k: s.clone_rollout(model, meta, c) for k, c in clones.items()})
        runs.update(s.demonstrations(model, meta, gains))
        for saved in read("trials.csv")[: len(s.METHODS)]:
            name = saved["method"]
            result = s.result(seed, name, runs[name])
            self.assertEqual(result["passed"], int(saved["passed"]))
            self.assertAlmostEqual(result["miss_m"], float(saved["miss_m"]), delta=1e-5)

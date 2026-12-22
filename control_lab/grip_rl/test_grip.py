"""Check split integrity, checkpoint selection and native Kinetic replay."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from control_lab.grip import replay_inputs
from studio_engine import simulate
from studio_engine.engine import _rollout

from .benchmark import COUNT, summarize
from .env import TESTS, TRAIN, VALID, rollout, setup

RESULTS = Path(__file__).resolve().parent / "results"


def rows(file):
    with (RESULTS / file).open(newline="") as f:
        return list(csv.DictReader(f))


class GripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = json.loads((RESULTS / "policy.json").read_text())
        cls.cases = rows("benchmark.csv")

    def test_selection_and_disjoint_seeds(self):
        seen = set(range(VALID, VALID + 48))
        for run in self.policy["runs"]:
            seed = run["seed"]
            log = rows(f"train-{seed}.csv")
            self.assertEqual(len(log), 1536)
            start = TRAIN + seed * 3000
            for sign in ("1", "-1"):
                seeds = [int(x["seed"]) for x in log if x["sign"] == sign]
                self.assertEqual(seeds, list(range(start, start + 768)))
            self.assertTrue(seen.isdisjoint(seeds))
            seen.update(seeds)
            validation = json.loads((RESULTS / f"validation-{seed}.json").read_text())
            self.assertEqual(run, max(validation, key=lambda x: x["reward"]))
        self.assertEqual(
            self.policy["selected"], max(self.policy["runs"], key=lambda x: x["reward"])
        )
        for start in TESTS.values():
            test = set(range(start, start + COUNT))
            self.assertTrue(seen.isdisjoint(test))
            seen.update(test)

    def test_pairing_and_summary(self):
        self.assertEqual(
            summarize(self.cases), json.loads((RESULTS / "summary.json").read_text())
        )
        lookup = {(r["task"], r["seed"], r["policy"]): r for r in self.cases}
        selected = "run" + str(self.policy["selected"]["seed"])
        for row in self.cases:
            task, seed = row["task"], row["seed"]
            control = lookup[task, seed, "firm"]
            for key in (
                "mass_kg",
                "friction",
                "estimated_n",
                "target",
                "goal",
                "direction",
                "distractors",
            ):
                self.assertEqual(control[key], row[key])
            if row["policy"] == "rl":
                self.assertEqual(row, dict(lookup[task, seed, selected], policy="rl"))
            self.assertEqual(
                int(row["passed"]), all(int(v) for v in list(row.values())[-7:])
            )

    def test_baselines_match_studio(self):
        for mode in ("standard", "firm", "precision"):
            env = setup("validation", VALID, mode)
            native = simulate(env[0], None, render=False)
            result = rollout(env, mode)
            self.assertEqual(native, {key: result[key] for key in native})

    def test_closed_loop_replay(self):
        for task, seed in TESTS.items():
            env = setup(task, seed, "rl")
            cfg, scene, model, nsub, _, plan = env
            result, trajectory, arrays = rollout(
                env, "rl", self.policy["selected"]["weights"], record=True
            )
            np.testing.assert_array_equal(trajectory[0][:, :7], plan[0][:, :7])
            actual, summary = _rollout(
                model, nsub, cfg, scene, False, replay=replay_inputs(model, trajectory)
            )
            for key, values in arrays.items():
                np.testing.assert_array_equal(values, actual[key])
            self.assertEqual(summary, {k: result[k] for k in summary})
            row = next(
                r for r in self.cases if r["policy"] == "rl" and int(r["seed"]) == seed
            )
            self.assertEqual(result["success"], bool(int(row["passed"])))
            self.assertAlmostEqual(
                result["mean_pad_n"], float(row["mean_pad_n"]), places=3
            )
            self.assertEqual(
                hashlib.sha256(trajectory[0].tobytes()).hexdigest(),
                row["command_sha256"],
            )

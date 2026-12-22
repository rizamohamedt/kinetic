"""Check independent layouts, frozen predictions, decisions and a native replay."""

import json
import unittest
from pathlib import Path

import numpy as np

from .report import load, metrics, summarize
from .study import (
    BLOCKS,
    PLANS,
    TEST,
    decide,
    evaluate,
    failed,
    fit,
    history,
    threshold,
)

RESULTS = Path(__file__).resolve().parent / "results"


class RiskTests(unittest.TestCase):
    def test_disjoint_layouts_and_selection(self):
        seen = set(TEST)
        for block in BLOCKS:
            seeds = {int(r["seed"]) for r in history(block)}
            self.assertTrue(seeds.isdisjoint(seen))
            seen.update(seeds)
        self.assertEqual(len(seen), 4000)
        model = fit()
        candidates = model["validation_candidates"]
        winner = max(candidates, key=lambda c: c["f2"])
        self.assertEqual(model["selected_cost"], winner["miss_cost"])
        self.assertEqual(model["cutoffs_n"], winner["cutoffs_n"])

    def test_threshold_ties_and_no_failures(self):
        def trial(mass, success):
            return {"mass": mass, "friction": 0.5, "standard_success": success}

        rows = [trial(0.25, True), trial(0.5, True), trial(0.5, False)]
        self.assertIsNone(threshold(rows, "standard", 1))
        self.assertEqual(threshold(rows, "standard", 2), 9.81 * 0.5)
        self.assertIsNone(threshold(rows[:-1], "standard", 10))

    def test_only_pre_action_fields_used(self):
        rows = history("stress")
        model = fit()
        for p in PLANS:
            fields = ("mass", "friction", p + "_success")
            minimal = [{k: r[k] for k in fields} for r in rows]
            self.assertEqual(threshold(rows, p, 2), threshold(minimal, p, 2))
        for row in load(RESULTS, "predictions.csv"):
            holds = decide(row["mass"], row["friction"], model["cutoffs_n"])
            for p in PLANS:
                self.assertEqual(str(holds[p]), row[p + "_hold"])

    def test_metrics_and_undefined_rates(self):
        truth = np.array([True, True, False, False, False])
        flags = np.array([True, False, True, True, False])
        r = metrics(flags, truth)
        self.assertEqual([r[k] for k in ("tp", "fn", "fp", "tn")], [1, 1, 2, 1])
        self.assertEqual(r["recall"], 0.5)
        self.assertEqual(r["precision"], 1 / 3)
        self.assertIsNone(metrics(~truth, truth & False)["recall"])
        self.assertIsNone(metrics(flags & False, truth)["precision"])

    def test_report_and_paired_routing(self):
        report = summarize(RESULTS)
        self.assertEqual(report, json.loads((RESULTS / "summary.json").read_text()))
        base = report["routing"]["standard"]["passed"]
        gate = report["routing"]["first_allowed"]
        self.assertEqual(
            base + gate["gains_vs_standard"] - gate["losses_vs_standard"],
            gate["passed"],
        )
        self.assertEqual(sum(gate["plan_counts"].values()), len(TEST))
        pooled = report["support"]["pooled"]
        self.assertEqual(len(report["errors"]), pooled["fp"] + pooled["fn"])
        self.assertEqual(pooled["n"], len(TEST) * len(PLANS))

    def test_native_replay(self):
        outcomes = load(RESULTS, "outcomes.csv")
        for expected in [outcomes[0], next(r for r in outcomes if failed(r, "firm"))]:
            actual = evaluate((int(expected["seed"]) - 100001, True))
            for p in PLANS:
                self.assertEqual(failed(actual, p), failed(expected, p))


if __name__ == "__main__":
    unittest.main()

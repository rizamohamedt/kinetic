"""Numerical checks for the standard-library paired audit."""

import random
import unittest
from decimal import InvalidOperation

if __package__:
    from . import paired_audit as audit
else:
    import paired_audit as audit


class NumericalTests(unittest.TestCase):
    def test_units_and_limits(self):
        self.assertEqual(audit.units("0.750000001") - audit.units("0.75"), 1)
        for value in ("nan", "Infinity", "101", "0.0000000001", ""):
            with self.assertRaises((ValueError, InvalidOperation)):
                audit.units(value)

    def test_bootstrap_preserves_rows(self):
        a, b, c = audit.bootstrap(
            [[2, 3, 5], [-2, -3, -5], [0, 0, 0]], 30, random.Random(4)
        )
        self.assertGreater(len(set(a)), 1)
        self.assertEqual(b, [-v for v in a])
        self.assertEqual(c, [0] * 30)

    def test_exact_two_clip_distribution(self):
        # All four bootstrap resamples of the two deltas −1 and 3.
        s = audit.SCALE
        row = audit.metric([0, 3 * s], [s, 0], [-2 * s, 2 * s, 2 * s, 6 * s])
        self.assertEqual(row["mean_delta"], 1)
        self.assertEqual(row["median_delta"], 1)
        self.assertEqual(row["ci95"], [-0.85, 2.85])
        self.assertEqual([row[k] for k in ("wins", "ties", "losses")], [1, 0, 1])

    def test_fixed_split_sizes(self):
        rows = []
        for split, gain in (("real", "0.2"), ("synthetic", "0"), ("synthetic", "0")):
            row = {"split": split}
            for metric in audit.SCORES:
                row["real3_" + metric] = gain
                row["frozen_" + metric] = "0"
                row["control_" + metric] = gain
            rows.append(row)
        result = audit.analyze(rows, "control", 100, random.Random(3))
        self.assertEqual(result["vs_static"]["ssim"]["ci95"], [0.066666667] * 2)
        self.assertEqual(result["vs_control"]["ties_both"], 3)
        self.assertEqual(result["vs_control"]["psnr"]["ci95"], [0.0] * 2)


class ReleaseTests(unittest.TestCase):
    def test_high_precision_join(self):
        source, controls = (
            audit.load(audit.ROOT / p) for p in (audit.CLIPS, audit.VARIANTS)
        )
        backwards = dict(reversed(list(controls.items())))
        self.assertEqual(audit.match(source, backwards)[0], "five_plane")
        row = next(iter(backwards.values()))
        row["frozen_ssim"] = "0.99999"
        with self.assertRaisesRegex(ValueError, "Reports disagree"):
            audit.match(source, backwards)
        backwards.popitem()
        with self.assertRaisesRegex(ValueError, "Unequal clip sets"):
            audit.match(source, backwards)

    def test_release_numbers(self):
        results = audit.audit(draws=60)
        self.assertEqual(results, audit.audit(draws=60))
        groups = results["groups"]
        self.assertEqual(len(results["synthetic_scenes"]), 14)
        self.assertEqual(
            sum(row["n"] for row in results["synthetic_scenes"].values()), 196
        )
        self.assertEqual(groups["outside_development"]["n"], 336)
        self.assertEqual(groups["real_outside_development"]["n"], 152)
        all_static = groups["all"]["vs_static"]
        self.assertEqual(all_static["wins_both"], 339)
        self.assertEqual(all_static["losses_both"], 7)
        self.assertEqual(all_static["mixed"], 14)
        self.assertEqual(all_static["ssim"]["mean_delta"], 0.126560152)
        self.assertEqual(all_static["psnr"]["mean_delta"], 1.783758594)
        other = groups["all"]["vs_five_plane"]
        self.assertEqual(other["ties_both"], 196)
        self.assertEqual(other["wins_both"], 76)
        self.assertEqual(other["ssim"]["mean_delta"], 0.000583939)
        self.assertEqual(groups["real"]["vs_five_plane"]["revisit_psnr"]["wins"], 94)
        for row in groups.values():
            for label in ("vs_static", "vs_five_plane"):
                scores = row[label]
                for k in audit.SCORES:
                    self.assertEqual(
                        sum(scores[k][a] for a in ("wins", "ties", "losses")), row["n"]
                    )


if __name__ == "__main__":
    unittest.main()

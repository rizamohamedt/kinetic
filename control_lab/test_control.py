"""Offline tests. Run from Kinetic or set KINETIC_ROOT."""
import os
from hashlib import sha256
from pathlib import Path
import csv
import json
from tempfile import TemporaryDirectory
import unittest

import control_cli as cli
import h5py
import numpy as np
from grip import plan, replay_inputs

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv('KINETIC_ROOT', os.getcwd())).resolve()
cli.load(ROOT)
from studio_engine import engine
from studio_engine.predict import predict


def recording(i, stress):
    cfg = engine.normalize(cli.trials.config(i, stress))
    scene = engine.describe(cfg)
    model, n = engine.build(cfg, scene, False)
    scene['physics_hz'] = n * cfg['fps']
    return cfg, scene, model, n


class ControlTests(unittest.TestCase):
    def test_native_replay_identity(self):
        """Our replay wrapper must reproduce the native planner exactly."""
        cfg, scene, model, n = recording(1, True)
        original, expected = engine._rollout(model, n, cfg, scene, False)
        controls = replay_inputs(model, engine.plan(model, scene))
        replay, actual = engine._rollout(model, n, cfg, scene, False, replay=controls)
        self.assertEqual(expected, actual)
        for field in original:
            np.testing.assert_array_equal(original[field], replay[field])

    def test_bounds_and_unchanged_start(self):
        for i in range(3):
            cfg, scene, m, n = recording(i, True)
            stock, stock_xyz, stock_phases = engine.plan(m, scene)
            proposed, xyz, phases = plan(m, scene)
            np.testing.assert_array_equal(stock[stock_phases < 2], proposed[phases < 2])
            self.assertTrue(np.all(proposed >= m.actuator_ctrlrange[:, 0]))
            self.assertTrue(np.all(proposed <= m.actuator_ctrlrange[:, 1]))
            self.assertLessEqual(abs(np.diff(proposed[:, 7:], axis=0)).max() * cfg['fps'], 0.05)
            np.testing.assert_array_equal(proposed[:, 7], proposed[:, 8])
            np.testing.assert_array_equal(m.actuator_forcerange[-2:], [[-22, 22], [-22, 22]])
            self.assertEqual(len(phases), 225)
            for phase in range(9):
                delta = xyz[phases == phase][-1] - stock_xyz[stock_phases == phase][-1]
                dz = -0.0028 if phase in (5, 6) else 0.
                np.testing.assert_allclose(delta, [0., 0., dz], atol=1e-12)

    def test_no_mass_or_friction_input(self):
        for i in (0, 424, 872):
            outputs = []
            for stress in (True, False):
                _, scene, m, _ = recording(i, stress)
                outputs.append(plan(m, scene)[0])
            np.testing.assert_array_equal(*outputs)

    def test_hdf5_replay_and_open_jaws(self):
        with TemporaryDirectory(dir=HERE) as folder:
            trace, repeat, opened = [Path(folder) / f'{s}.h5' for s in ('trace', 'repeat', 'open')]
            score = cli.evaluate(cli.trials.config(1, True), path=trace)
            self.assertFalse(score['stock_success'])
            self.assertTrue(score['success'])
            self.assertTrue(score['replay_match'])
            self.assertTrue(predict(trace, repeat, render=False)['success'])
            self.assertFalse(predict(trace, opened, keep_open=True, render=False)['success'])
            with h5py.File(trace) as original, h5py.File(repeat) as copy:
                for key in ('sim_qpos', 'sim_qvel', 'sim_ctrl', 'objects', 'force', 'goal_contact'):
                    np.testing.assert_array_equal(original[key][:], copy[key][:])

    def test_integrated_api(self):
        cfg = cli.trials.config(1, True)
        expected = cli.evaluate(cfg)
        self.assertTrue(expected['success'])
        via_api = engine.simulate({**cfg, 'grip': 'firm'}, None, render=False)
        for k, v in via_api.items():
            if not isinstance(v, (dict, list)):
                self.assertEqual(v, expected[k], k)

    def test_friction_explanation(self):
        from explain import explain
        counts = explain(HERE / 'results/stress.csv')
        self.assertEqual(counts['stock']['counts']['exceeds_static_failures'], 184)
        self.assertEqual(counts['stock']['counts']['exceeds_at_peak_only_failures'], 27)
        self.assertEqual(counts['overlay']['counts']['exceeds_static_failures'], 1)

    def test_infeasible_grip_was_attempted(self):
        record = cli.evaluate(cli.trials.config(424, True))
        self.assertFalse(record['success'])
        self.assertGreater(record['bilateral_frames'], 0)
        self.assertEqual(record['physics_steps'], 6720)
        self.assertIn('lifted_while_grasped', record['reason'])

    def test_published_tables(self):
        results = HERE / 'results'
        report = json.loads((results / 'summary.json').read_text())
        # The initial study used the stock API and explicit replay inputs.
        # The integrated route was verified separately after adding the switch.
        integration = json.loads((results / 'integrated.json').read_text())
        self.assertEqual(integration['installed_grip_sha256'], report['sha256']['grip.py'])
        self.assertEqual(integration['verification_sha256'],
                         sha256((HERE / 'verify_integrated.py').read_bytes()).hexdigest())
        # Precision has its own source receipt. Preserve the historical study
        # and require new paired outputs to reproduce its two earlier plans.
        from control_lab.check_precision import verify
        verify()
        current = json.loads((results / 'precision' / 'hashes.json').read_text())
        for name, digest in report['sha256'].items():
            if name == 'studio_engine/engine.py':
                digest = integration['engine_sha256']
            folder = results if name.endswith('.csv') else (ROOT if '/' in name or name == 'trials.py' else HERE)
            relative = (folder / name).relative_to(ROOT).as_posix()
            self.assertEqual(sha256((folder / name).read_bytes()).hexdigest(),
                             current.get(relative, digest), name)
        suites = {}
        for suite in ('stress', 'standard'):
            with (results / (suite + '.csv')).open() as stream:
                rows = list(csv.DictReader(stream))
            suites[suite] = rows
            self.assertEqual(integration[suite]['matching_trials'], len(rows))
            self.assertEqual(integration[suite]['successes'], report[suite]['new_successes'])
            self.assertEqual([int(r['seed']) for r in rows], list(range(100001, 101001)))
            for i, row in enumerate(rows):
                cfg = cli.trials.config(i, suite == 'stress')
                self.assertTrue(all(str(v) == row[k] for k, v in cfg.items()))
                self.assertEqual(row['replay_match'], 'True')
                self.assertLessEqual(float(row['peak_actuator_N']), 22.)
                self.assertLessEqual(float(row['max_command_mm_s']), 50.)
                self.assertGreaterEqual(float(row['min_slide_command_mm']), 0.)
                self.assertLessEqual(float(row['max_slide_command_mm']), 40.)
            self.assertEqual(report[suite]['new_successes'], sum(r['success'] == 'True' for r in rows))
            self.assertEqual(report[suite]['stock_successes'], sum(r['stock_success'] == 'True' for r in rows))
            self.assertEqual(report[suite]['regressed'], sum(
                r['stock_success'] == 'True' and r['success'] == 'False' for r in rows))
            # Some Kinetic distributions omit the optional original run logs.
            old_path = ROOT / 'tests' / (suite + '.csv')
            if old_path.exists():
                with old_path.open() as stream:
                    old = list(csv.DictReader(stream))
                self.assertEqual(len(old), len(rows))
                for x, y in zip(old, rows):
                    self.assertEqual((x['seed'], x['success'], x['reason']),
                                     (y['seed'], y['stock_success'], y['stock_reason']))
        self.assertEqual([r['ctrl_sha256'] for r in suites['standard']],
                         [r['ctrl_sha256'] for r in suites['stress']])


if __name__ == '__main__':
    unittest.main()

"""Verify recorded physics, camera labels, tactile units and local grammar."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
import json
import csv
import h5py
import numpy as np
from prompt import parse,EXAMPLE
from studio_engine import simulate
from studio_engine.predict import predict

ROOT=Path(__file__).resolve().parent

class TestInteraction(unittest.TestCase):
    def test_scenarios(self):
        c=parse(EXAMPLE)
        self.assertEqual((c['room'],c['object'],c['goal']),('kitchen','mug','bowl'))
        c=parse('Move the blue cylinder into a green bin in the warehouse, right to left, with no extra props')
        self.assertEqual((c['room'],c['color'],c['goal_color'],c['direction'],c['distractors']),('warehouse','blue','green','right_to_left',0))
        c=parse('In the lab, stack a red block weighing 270 g on the black pedestal with friction 0.11')
        self.assertEqual((c['room'],c['mass'],c['friction'],c['goal']),('lab',.27,.11,'pedestal'))
        for s in ('throw a red mug into a tray','put two plates in a bin','put a blue mug and a red block into the bin'):
            with self.assertRaises(ValueError):parse(s)
    def test_observations(self):
        # Exercise both physical outcomes even on machines without OpenGL.
        render = os.getenv('STUDIO_TEST_RGB') == '1'
        with TemporaryDirectory(prefix='kinetic-workflow-') as tmp:
            source, opened = Path(tmp) / 'pick.h5', Path(tmp) / 'open.h5'
            simulate(parse(EXAMPLE, {'seed': 0}), source, render=render)
            predict(source, opened, keep_open=True, render=render)
            for path, success in ((source, True), (opened, False)):
                with self.subTest(scenario=path.stem), h5py.File(path) as h:
                    self.assertEqual(json.loads(h.attrs['summary'])['success'], success)
                    self.assertEqual(len(h['time']), 169)
                    self.assertEqual(h['action'].shape, h['qpos'].shape)
                    np.testing.assert_allclose(h['action'][:-1], h['sim_ctrl'][1:], atol=1e-6)
                    np.testing.assert_allclose(h['tactile'][:].sum((-1, -2)), h['force'][:], atol=1e-5)
                    np.testing.assert_allclose(h['pressure_kpa'][:] * 306 / 256000, h['tactile'][:], atol=1e-6)
                    scene = json.loads(h.attrs['scene'])
                    for camera in ('camera', 'wrist_camera'):
                        self.assertEqual((scene[camera]['height'], scene[camera]['width']), (240, 320))
                    self.assertEqual(h['wrist_pose'].shape, (169, 7))
                    self.assertTrue(np.isfinite(h['wrist_pose'][:]).all())
                    if render:
                        for key in ('wrist_rgb', 'rgb'):
                            self.assertEqual(h[key].shape, (169, 240, 320, 3))
                        self.assertEqual(h['depth'].shape, (169, 240, 320))
                        self.assertTrue(np.isfinite(h['depth'][:]).all())
    def test_paired_layouts(self):
        def load(name):
            with open(ROOT/'tests'/(name+'.csv')) as f:items=list(csv.DictReader(f))
            s=json.loads((ROOT/'tests'/(name+'.json')).read_text())
            self.assertEqual(len(items),s['tests'])
            self.assertEqual(sum(r['success']=='True' for r in items),s['successes'])
            return [(r['seed'],r['object'],r['goal'],r['direction'],r['distractors']) for r in items]
        self.assertEqual(load('standard'),load('stress'))

if __name__=='__main__':unittest.main()

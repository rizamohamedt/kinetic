"""Functional contracts for the local HTTP service, SDK and installed trial tables."""
import base64
import csv
import http.client
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from zipfile import ZipFile

import h5py
import numpy as np
from PIL import Image

import kinetic
import server
import service
from control_lab.precision import summarize
from studio_engine.predict import compare as compare_replay, predict as replay
import trials

ROOT = Path(__file__).resolve().parent
PREFIX = '/api/v1/'
SPEC = json.loads((ROOT / 'web/openapi.json').read_text())
NATIVE = all((ROOT / 'benchmark' / f'lib{name}.so').is_file()
             for name in ('handheld', 'fastsyn'))


def camera_request(count=3, encoding='PNG', width=128):
    # Asymmetric RGB channels detect an accidental BGR response.
    y, x = np.indices((128, width))
    rgb = np.stack((x, 255 - y, (x * 5 + y * 3) % 256), axis=-1).astype('uint8')
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format=encoding)
    image = base64.b64encode(buf.getvalue()).decode('ascii')
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = np.linspace(0, 0.04, count)
    k = [[104., 0., 63.5], [0., 104., 63.5], [0., 0., 1.]]
    return dict(image=image, c2w=poses.tolist(), K=[k] * count, workers=1), rgb


def heavy_scene():
    # Same geometry and load as stress trial 100425.
    cfg = trials.config(424, True)
    return dict(prompt='Move the red cylinder into the white bowl.',
                **{k: cfg[k] for k in service.SETTINGS if k in cfg})


class QuietHandler(server.Handler):
    def log_message(self, *args):
        pass


class HTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), QuietHandler)
        thread = Thread(target=cls.httpd.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(cls.httpd.shutdown)

    def request(self, path, payload=None, *, code=200, mime='application/json',
                content_type='application/json'):
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        headers = {} if body is None else {'Content-Type': content_type}
        conn = http.client.HTTPConnection('127.0.0.1', self.httpd.server_port, timeout=30)
        try:
            conn.request('GET' if body is None else 'POST', path, body, headers)
            res = conn.getresponse()
            data = res.read()
            self.assertEqual(res.status, code, data[:200])
            self.assertEqual(res.headers.get_content_type(), mime)
            self.assertEqual(int(res.headers['Content-Length']), len(data))
            if mime != 'application/json':
                return data
            parsed = json.loads(data)
            if code >= 400:
                self.assertEqual(set(parsed), {'error'})
                self.assertTrue(parsed['error'])
            return parsed
        finally:
            conn.close()

    def test_description_and_health(self):
        doc = self.request('/openapi.json')
        self.assertEqual(doc, SPEC)
        self.assertEqual(doc['openapi'], '3.1.0')
        self.assertEqual(doc['info']['version'], kinetic.VERSION)
        self.assertEqual(set(doc['paths']), {PREFIX + p for p in
                         ['health', 'benchmarks', 'fresh.csv', 'compare', 'predict']})
        def check_refs(x):
            if isinstance(x, dict):
                if '$ref' in x:
                    item = doc
                    for key in x['$ref'].removeprefix('#/').split('/'):
                        item = item[key]
                    self.assertIsInstance(item, dict)
                for v in x.values():
                    check_refs(v)
            if isinstance(x, list):
                for v in x:
                    check_refs(v)
        check_refs(doc)
        self.assertEqual(self.request(PREFIX + 'health'),
                         dict(status='ok', version=kinetic.VERSION, native=NATIVE))
        for name, required in [('ComparisonRequest', service.SETTINGS | {'prompt'}),
                               ('PredictionRequest', service.PREDICT)]:
            self.assertEqual(set(doc['components']['schemas'][name]['properties']), required)

    def test_camera_archive_and_rgb(self):
        for n, encoding in [(1, 'PNG'), (4, 'JPEG'), (81, 'PNG')]:
            with self.subTest(frames=n, encoding=encoding):
                query, first = camera_request(n, encoding)
                if encoding == 'JPEG':
                    with Image.open(io.BytesIO(base64.b64decode(query['image']))) as src:
                        first = np.array(src.convert('RGB'))
                raw = self.request(PREFIX + 'predict', query, mime='application/zip')
                with ZipFile(io.BytesIO(raw)) as z:
                    names = [f'frames/{i:05d}.png' for i in range(n)]
                    self.assertEqual(z.namelist(), ['camera.json', *names])
                    self.assertEqual(json.loads(z.read('camera.json')),
                        dict(frames=n, K=query['K'], c2w=query['c2w'],
                             model='parallax', scene='auto', workers=1))
                    frames = np.stack([np.array(Image.open(io.BytesIO(z.read(k)))) for k in names])
                self.assertEqual(frames.shape, (n, 128, 128, 3))
                self.assertEqual(frames.dtype, np.uint8)
                np.testing.assert_array_equal(frames[0], first)
                sdk = kinetic.predict(first, query['c2w'], query['K'], workers=1)
                np.testing.assert_array_equal(frames, sdk)

    @unittest.skipUnless(NATIVE, 'Native projection libraries are optional')
    def test_native_paths_preserve_input_rgb(self):
        query, first = camera_request()
        for scene, model in [('handheld', 'sprint'), ('outdoor', 'parallax'), ('outdoor', 'sprint')]:
            with self.subTest(scene=scene, model=model):
                req = dict(query, scene=scene, model=model)
                raw = self.request(PREFIX + 'predict', req, mime='application/zip')
                with ZipFile(io.BytesIO(raw)) as z:
                    image = np.array(Image.open(io.BytesIO(z.read('frames/00000.png'))))
                    np.testing.assert_array_equal(first, image)

    def test_camera_limits(self):
        good, _ = camera_request()
        invalid = [
            {}, [], camera_request(0)[0], camera_request(82)[0], camera_request(width=127)[0],
            dict(good, extra=True), dict(good, K=good['K'][:1]),
            dict(good, image='not a base64 string'), dict(good, image='YWJj'),
            dict(good, model='unsupported'), dict(good, scene='unknown'),
            *(dict(good, workers=n) for n in (0, 7, True, 1.5)),
        ]
        for field, i, j, value in [('c2w', 3, 3, 0), ('c2w', 1, 1, -1),
                                   ('c2w', 0, 3, 10001), ('c2w', 0, 0, .6),
                                   ('K', 0, 1, .5), ('K', 1, 1, 0), ('K', 0, 0, 10001)]:
            bad, _ = camera_request()
            bad[field][0][i][j] = value
            invalid.append(bad)
        for index, req in enumerate(invalid):
            with self.subTest(index=index):
                self.request(PREFIX + 'predict', req, code=400)
        self.request(PREFIX + 'predict', good, code=400, content_type='text/plain')

    def test_synchronous_capacity(self):
        # Reserve both slots locally to exercise the documented busy response.
        with service.SLOTS, service.SLOTS:
            for route in ('compare', 'predict'):
                self.request(PREFIX + route, {}, code=429)
            self.assertEqual(self.request(PREFIX + 'health')['status'], 'ok')
        example = SPEC['paths'][PREFIX + 'predict']['post']['requestBody']
        req = example['content']['application/json']['example']
        self.request(PREFIX + 'predict', req, mime='application/zip')

    def test_three_plan_comparison(self):
        query = heavy_scene()
        example = SPEC['paths'][PREFIX + 'compare']['post']['requestBody']
        self.assertEqual(query, example['content']['application/json']['example'])
        result = self.request(PREFIX + 'compare', query)
        parsed = self.request('/api/parse', query)
        self.assertEqual(parsed.pop('grip'), 'standard')
        self.assertEqual(result['config'], parsed)
        plans = result['plans']
        self.assertEqual(set(plans), set(kinetic.GRIPS))
        self.assertEqual(plans, kinetic.compare(parsed))
        self.assertEqual([plans[g]['success'] for g in kinetic.GRIPS], [False, False, True])
        self.assertEqual([plans[g]['frames'] for g in kinetic.GRIPS], [169, 225, 287])
        for p in plans.values():
            self.assertEqual(p['seed'], 100425)
            self.assertEqual(len(p['checks']), 7)
            self.assertEqual(all(p['checks'].values()), p['success'])
            self.assertEqual((p['fps'], p['physics_hz']), (20, 600))
        self.assertGreater(plans['precision']['max_lift'], .14)
        self.assertLess(plans['precision']['goal_error'], .001)
        # Keep the 448.2 g cylinder and geometry fixed, then improve traction.
        for friction, passed in [(.15, [False, True, True]), (.60, [True, True, True])]:
            with self.subTest(friction=friction):
                trial = self.request(PREFIX + 'compare', dict(query, friction=friction))
                self.assertEqual(trial['config']['mass'], .4482)
                self.assertEqual([trial['plans'][g]['success'] for g in kinetic.GRIPS], passed)

    def test_bad_task_settings(self):
        for options in [dict(seed=-1), dict(seed=2**53), dict(distractors=5),
                        dict(friction=0), dict(mass=.51), dict(mass=.009),
                        dict(direction='east'), dict(room='clinic'), dict(variation=1.1),
                        dict(grip='firm'), dict(count=2), dict(prompt=''), dict(prompt='x'*401),
                        dict(prompt='Rotate the red mug on the tray')]:
            with self.subTest(options=options):
                self.request(PREFIX + 'compare', {**heavy_scene(), **options}, code=400)

    def test_benchmarks_and_fresh_csv(self):
        evidence = self.request(PREFIX + 'benchmarks')
        self.assertEqual(len(evidence['clips']), 360)
        self.assertEqual(sum(r['split'] == 'real' for r in evidence['clips']), 164)
        self.assertIsInstance(evidence['films'], bool)
        raw = self.request(PREFIX + 'fresh.csv', mime='text/csv')
        self.assertEqual(raw, (ROOT / 'control_lab/results/precision/fresh.csv').read_bytes())
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
        self.assertEqual([int(r['seed']) for r in rows], list(range(300001, 301001)))
        for index, row in enumerate(rows):
            for k, v in trials.config(200000 + index, True).items():
                self.assertEqual(row[k], str(v), (row['seed'], k))
        self.assertEqual(summarize(rows), evidence['grips']['fresh'])
        self.assertEqual([sum(r[k+'_success'] == 'True' for r in rows)
                          for k in kinetic.GRIPS], [793, 998, 1000])
        self.assertEqual(evidence['grips']['fresh']['precision']['losses_vs_firm'], 0)


class SDK(unittest.TestCase):
    def test_precision_replay(self):
        # No renderer, no long-lived files. All three plans use actual physics.
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path, copy, opened = [Path(folder) / f'{n}.h5' for n in ('original', 'again', 'opened')]
            cfg = trials.config(424, True)
            expected = kinetic.compare(cfg)
            self.assertEqual([expected[g]['success'] for g in kinetic.GRIPS], [False, False, True])
            result = kinetic.simulate({**cfg, 'grip': 'precision'}, path, render=False)
            self.assertEqual(result, expected['precision'])
            self.assertTrue(replay(path, copy, render=False)['success'])
            self.assertFalse(replay(path, opened, render=False, keep_open=True)['success'])
            with h5py.File(path) as a, h5py.File(copy) as b, h5py.File(opened) as c:
                self.assertEqual(json.loads(a.attrs['config'])['grip'], 'precision')
                for name in ('sim_ctrl', 'sim_qpos', 'sim_qvel', 'force', 'objects', 'goal_contact'):
                    np.testing.assert_array_equal(a[name][:], b[name][:])
                np.testing.assert_array_equal(a['sim_ctrl'][:, :7], c['sim_ctrl'][:, :7])
                np.testing.assert_allclose(c['sim_ctrl'][:, 7:], .039)
            self.assertEqual(compare_replay(path, copy)['forecast']['object_rmse_m'], 0.)
            self.assertGreater(compare_replay(path, opened)['forecast']['object_final_error_m'], .2)

    def test_sdk_validation_and_standard_case(self):
        req, rgb = camera_request()
        summary = kinetic.record(seed=7)
        self.assertTrue(summary['success'])
        self.assertEqual(summary['frames'], 169)
        with self.assertRaises(ValueError):
            kinetic.predict(rgb.astype('f4'), req['c2w'], req['K'])
        req['K'][0][0][0] = float('nan')
        with self.assertRaises(ValueError):
            kinetic.validate_camera(req['c2w'], req['K'])


if __name__ == '__main__':
    unittest.main()

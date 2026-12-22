# Kinetic local API

Use the versioned HTTP routes to predict a camera move or compare three Panda grasp plans without creating a Studio job. Use the Python SDK for arrays and HDF5 recordings. The original Studio routes manage queued jobs, previews and dataset exports.

The [OpenAPI 3.1 document](../web/openapi.json) describes the five v1 routes and includes executable request examples. The [HTTP handler](../server.py) serves the same document at `GET /openapi.json`.

## Start and check the server

From the repository root with the local runtime installed, run

```sh
.runtime/bin/python server.py --port 8791
```

In a second terminal, use the address printed by the server. It chooses another local port if the requested one is occupied.

```sh
BASE=http://127.0.0.1:8791
curl -fsS "$BASE/api/v1/health"
curl -fsS "$BASE/openapi.json" -o kinetic-openapi.json
```

The server listens on IPv4 loopback. The Host header must be `127.0.0.1:PORT` or `localhost:PORT`. If the client sends Origin, it must match the HTTP origin exactly. Use a JSON object with `Content-Type: application/json` and a known body length from 1 through 15,999,999 bytes. The limit applies to the entire encoded request, including base64 and camera matrices.

## Versioned HTTP routes

| Method and path | Successful response | Scope |
|---|---|---|
| `GET /api/v1/health` | JSON with `status`, `version` and `native` | The version is the SDK release. The native flag checks the presence of both CPU libraries. |
| `GET /api/v1/benchmarks` | JSON with `clips`, `grips` and `films` | Cached measurements and a flag for the optional film viewer. No benchmark runs on request. |
| `GET /api/v1/fresh.csv` | UTF-8 CSV attachment | One paired trial per seed from 300001 through 301000. |
| `POST /api/v1/compare` | JSON with `config` and `plans` | Three physics-only runs on one shared scene. |
| `POST /api/v1/predict` | `application/zip` attachment | One 128 × 128 RGB PNG per camera pose plus `camera.json`. |

The [service adapters](../service.py) reject unknown v1 request fields. The two POST routes share two synchronous computation slots. A request that finds both occupied returns HTTP 429 immediately. The Studio job queue is separate.

### Compare grasp plans

This request reproduces the heavy cylinder in [the dynamics chapter](dynamics.md). The server runs all three controllers and returns their individual checks.

```sh
curl -fsS "$BASE/api/v1/compare" \
  -H 'Content-Type: application/json' \
  --data '{"prompt":"Move the red cylinder into the white bowl.","seed":100425,"mass":0.4482,"friction":0.1014,"distractors":1,"variation":1,"direction":"right_to_left"}'
```

The [prompt parser](../prompt.py) accepts one pick-and-place instruction, 3–400 characters after trimming. Name one mug, cylinder or block and one bowl, tray, bin or pedestal. A cup maps to a mug, a cube to a block and a box to a bin. Recognized settings written in the prompt take precedence over conflicting fields. For reproducible tests keep numeric settings in the JSON fields.

| Request field | Accepted values | Default |
|---|---|---|
| `prompt` | Supported English instruction | Required |
| `seed` | Integer 0 through 9,007,199,254,740,991 | 0 |
| `mass` | 0.01–0.50 kg | 0.08 |
| `friction` | 0.001–5, dimensionless fingertip sliding coefficient | 1.5 |
| `distractors` | Integer 0–4 | 2 |
| `variation` | 0–1 scale for seeded placement and camera jitter | 0.6 |
| `direction` | `left_to_right` or `right_to_left` | `left_to_right` |
| `room` | `kitchen`, `lab` or `warehouse` | `kitchen` |

Omit `grip` from a v1 comparison. The response contains `plans.standard`, `plans.firm` and `plans.precision`. Each includes `success`, the seven Boolean `checks` and `reason`. HTTP 200 means the computation completed. A slipped object produces `success: false` in that plan.

Distances are metres, speed is metres per second, time is seconds and `final_tilt_deg` is degrees. `goal_error` measures horizontal center distance. `peak_force` is the largest sampled normal load on either finger in newtons. `peak_forces` lists left and right peaks, while `peak_total_force` is the largest simultaneous sum. The simulator records at 20 Hz and integrates at 600 Hz. A peak between recorded samples can exceed the reported value.

### Forecast a camera move

The request requires `image`, `c2w` and `K`. Use base64-encoded PNG or JPEG bytes without a data URI prefix. The decoded dimensions must already be 128 × 128. Each of the 1–81 poses has a matching intrinsic matrix, including the first input view.

| Field | Shape or values | Convention |
|---|---|---|
| `c2w` | T × 4 × 4 | Row-major camera-to-world transforms. Camera axes point right, down and forward. Use translations in metres. |
| `K` | T × 3 × 3 | Row-major pinhole matrices in pixels at the supplied resolution. Repeat a fixed matrix T times. |
| `model` | `parallax` or `sprint` | Handheld projection method. Defaults to `parallax`. |
| `scene` | `auto`, `handheld` or `outdoor` | Defaults to `auto`. Outdoor always selects the native outdoor renderer. |
| `workers` | Integer 1–6 | Native CPU render workers. Defaults to 6. The Python handheld method ignores the count after validation. |

Supply finite values. Each rotation must be orthonormal with positive determinant. The last transform row is `[0,0,0,1]`. Translation components have absolute value at most 10,000. Intrinsics have the form `[[fx,0,cx],[0,fy,cy],[0,0,1]]` with focal lengths at least 1 and every entry bounded in magnitude by 10,000. The [SDK validator](../kinetic.py) checks the matrices and equal path lengths at runtime.

Auto selects handheld when every entry of the initial pose differs from the identity by at most 0.1. Otherwise it selects outdoor, which assumes a z-up world. Choose the scene explicitly if the world origin would trigger the wrong method. The renderer receives the complete prescribed path and one image. It does not infer a trajectory or control a robot.

The following Python example creates its own RGB input and checks that the ZIP preserves frame zero. Adjust the port to match the running server.

```python
import base64
import io
import json
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

base = "http://127.0.0.1:8791"
first = np.full((128, 128, 3), [187, 99, 41], dtype=np.uint8)
first[24:72, 36:84] = [12, 73, 215]
buf = io.BytesIO()
Image.fromarray(first).save(buf, format="PNG")
c2w = np.repeat(np.eye(4)[None], 3, axis=0)
c2w[:, 0, 3] = [0, 0.02, 0.04]
K = np.repeat(np.array([[[104, 0, 63.5], [0, 104, 63.5], [0, 0, 1]]]), 3, axis=0)
body = {
    "image": base64.b64encode(buf.getvalue()).decode("ascii"),
    "c2w": c2w.tolist(),
    "K": K.tolist(),
    "scene": "handheld",
}
request = Request(base + "/api/v1/predict", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
with urlopen(request, timeout=30) as response:
    archive = response.read()
with ZipFile(io.BytesIO(archive)) as z:
    camera = json.loads(z.read("camera.json"))
    rgb0 = np.array(Image.open(io.BytesIO(z.read("frames/00000.png"))))
    np.testing.assert_array_equal(rgb0, first)
    print(camera["frames"], z.namelist())
```

The ZIP includes `frames/00000.png` through `frames/{T-1:05d}.png`. For JPEG input, frame zero matches the decoded RGB image. Metadata stores the submitted camera arrays, frame count and requested settings including defaults. An automatic scene remains labeled `auto` in this metadata.

### Read benchmark evidence

```sh
curl -fsS "$BASE/api/v1/benchmarks" -o evidence.json
curl -fsS "$BASE/api/v1/fresh.csv" -o fresh.csv
```

Each of the 360 clip rows identifies its split and development flag. Camera scores use the prefixes `real3_`, `sprint_`, `five_plane_` and `frozen_`. PSNR is in dB and SSIM is dimensionless. Absent scores are null. The [camera chapter](geometry.md) explains the score variants. The grip summaries cover `standard`, `stress`, `stress2` and `fresh`. Their `median_goal_error_mm` uses millimetres over all attempts. Individual CSV goal errors are in metres.

### Errors

Handled errors use a JSON object with an `error` string. HTTP 400 covers invalid requests, unsupported tasks and parameter errors. HTTP 404 indicates a missing local episode or asset. HTTP 429 means both v1 computation slots are busy. Retry after one finishes. HTTP 503 on prediction indicates a missing native library. Run `make native` from the repository root or select the Python handheld route. A health response only checks for filenames.

## Python SDK

Import [kinetic.py](../kinetic.py) from the repository root. Python calls run in the current process and need no HTTP server.

```python
import kinetic

task = "Place the red mug in a white bowl."
cfg = kinetic.parse(task, {"seed": 7, "mass": 0.12})
plans = kinetic.compare(cfg)
print({key: score["success"] for key, score in plans.items()})
score = kinetic.record(task, seed=7, grip="precision")
print(score["duration"], score["goal_error"])
```

| Call | Result and side effects |
|---|---|
| `kinetic.parse(prompt, settings=None)` | Normalized Panda configuration. In addition to the comparison fields it accepts `grip` set to `standard`, `firm` or `precision`. |
| `kinetic.compare(config)` | Three plan summaries. Pass a normalized configuration, or specify scene keys directly. A prompt string inside this dictionary is metadata. |
| `kinetic.record(prompt, output=None, **settings)` | A single summary. Omit the path for physics only. A new HDF5 path enables rendering. Existing paths raise `FileExistsError`. |
| `kinetic.simulate(config, path, render=False)` | Lower-level scene simulation. Pass `None` for no file or a destination for HDF5. This call can replace an existing file. Rendering defaults to true when omitted. |
| `kinetic.validate_camera(c2w, K)` | Validated NumPy float64 camera arrays, or `ValueError`. |
| `kinetic.predict(first, c2w, K, model="parallax", scene="auto", workers=6)` | RGB uint8 array with shape T × 128 × 128 × 3. Input `first` must be a 128 × 128 × 3 RGB uint8 NumPy array. |

For example, reuse `first`, `c2w` and `K` from the camera example to compare the in-process and HTTP outputs. The recording example writes an episode without camera images and replays it with the jaws open.

```python
import kinetic
from studio_engine.predict import predict as replay

frames = kinetic.predict(first, c2w, K, scene="handheld")
np.testing.assert_array_equal(frames[0], rgb0)
config = kinetic.parse("Move the blue cylinder into the tray.", {"grip": "precision"})
kinetic.simulate(config, "trial.h5", render=False)
outcome = replay("trial.h5", "opened.h5", keep_open=True, render=False)
print(outcome["success"])
```

The lower-level [scene configuration](../studio_engine/scene.py) accepts mass from 0.005 to 2 kg, 5–60 fps and 64–1920 by 64–1080 pixels. The prompt interface limits mass to 0.01–0.50 kg and uses default resolution and frame rate. The [recording format](../studio_engine/README.md) includes the arm's seven target angles in radians and the two slide targets in metres. The [replay code](../studio_engine/predict.py) receives initial physical state, simulation parameters and the entire command plan.

## Legacy Studio routes

Studio uses the same local server and POST encoding. Its [job runner](../server.py) admits up to four queued or running jobs and processes one job at a time. A Panda batch can render two episodes concurrently. Job status lives in memory. Saved recordings remain under `runs/` across restarts.

### Create and monitor a job

```sh
curl -fsS "$BASE/api/parse" -H 'Content-Type: application/json' \
  --data '{"prompt":"Put a red block on the gray pedestal.","grip":"firm"}'
curl -fsS "$BASE/api/start" -H 'Content-Type: application/json' \
  --data '{"kind":"panda","prompt":"Put a red block on the gray pedestal.","grip":"firm","seed":7,"count":1}'
```

| Method and path | Contract |
|---|---|
| `POST /api/parse` | Accepts a prompt with optional settings including `grip`. Returns the normalized configuration without starting a job. |
| `POST /api/start` | Accepts one of the job specifications below. Returns a 12-character lowercase hexadecimal job `id`. |
| `GET /api/job/{id}` | Reports `status`, `done` and `total`. Status progresses from `queued` to `running` then `done` or `error`. A failed job has an `error` message. |

| Job `kind` | Input and output |
|---|---|
| `panda` or omitted | A prompt is required. Optional settings include `grip` and `count` from 1 to 12. Episode seeds increment from the starting seed. The disk check allows 100,000,000 free bytes per episode. Completion returns episode `ids` and the number `passed`. |
| `arm`, `mobile`, `humanoid` | One [secondary robot recording](../robots_lab/README.md) with optional integer `seed`. The result includes `ids` and `passed`. |
| `replay`, `keep_open` | Specify an existing Panda episode ID as `source`. The result includes `ids`, `passed` and comparison `metrics`. The intervention keeps both jaw targets at 39 mm. |
| `photo` | Send `image` as base64, `route` as `pan`, `orbit`, `push` or `tilt`, and `amount` from 0.05 to 1. Optional `mode` is `geometry`, `rapid` or `sprint`. The [preview generator](../preview.py) accepts up to 24 megapixels, resizes to 128 × 128 and assumes calibration. The result includes `preview` and `download` URLs. |

A completed recording may have zero successful placements. Check the job status before using its outputs and inspect the episode's own summary for physical success. Generated episode IDs combine the job ID, a hyphen and a four-digit index starting at `0000`. The bundled Panda demos use `example` and `open`.

### Inspect and export recordings

| GET path | Response |
|---|---|
| `/api/list` | Available recording IDs, summaries, configurations, file sizes in bytes and modification timestamps in Unix seconds. |
| `/api/episode/{episode}` | Scene, configuration, summary, dataset shapes and selected numeric trajectories rounded to six decimals. The set of channels depends on robot type. |
| `/api/file/{episode}` | Original HDF5 recording as an attachment. |
| `/api/stream/{episode}?view=rgb` | JPEG contact sheet in row-major time order. Other accepted views are `wrist_rgb`, `depth`, `segmentation`, `onboard_rgb`, `robot_rgb` and `rgb_onboard` when recorded. Depth and labels use display colors. Read HDF5 for numerical samples. |
| `/api/archive?ids=example,open` | ZIP of 1–48 comma-separated episode IDs, with HDF5 files and `manifest.json`. |
| `/api/lerobot?ids=example,open` | ZIP of 1–48 compatible Panda episodes in [LeRobot v3 image format](../lerobot_agent/__init__.py). Use matching resolution and rate. Wrist RGB is exported only when every episode contains it. |
| `/api/photo/{id}` | Animated WebP preview from a completed photo job. |
| `/api/frames/{id}` | ZIP containing the photo job's 81 PNG frames and camera metadata at 20 fps. |

### Retrieve Studio evidence

| GET path | Response |
|---|---|
| `/api/evidence` | Stored Standard-controller trial summaries and the demo intervention comparison. |
| `/api/standard.csv` | Original standard-load trials. |
| `/api/stress.csv` | Original stress trials. |
| `/api/firm-stress.csv` | Paired Standard and Firm stress trials with force and speed audits. |
| `/api/memory` | PNG summary of the camera revisit experiment. |
| `/api/memory.csv` | Per-comparison revisit errors, masks and coverage statistics. |

Run `.runtime/bin/python -m unittest test_service` to check the [HTTP and SDK contracts](../test_service.py) using an ephemeral loopback server.

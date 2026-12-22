# Panda physics for static sites

The browser computes the joint plan and simulates each grasp with MuJoCo 4.2.0 WebAssembly. The build embeds the Panda collision meshes, parameterized MJCF and the NumPy random draws for 1,000 initial layouts. A bounded in-memory cache reuses up to 32 joint plans. Every call constructs a fresh model and integrates the equations of motion with the chosen mass, contact friction and jaw gains.

From this directory, with the project's Python environment already installed, run

```sh
npm ci --ignore-scripts
npm run build
npm test
```

Serve the entire `dist/` directory at `/physics/`, including the [notices](NOTICE.md) and license files. Serve `.wasm` as `application/wasm` and JavaScript as ES modules. No backend, external runtime fetches or cross-origin isolation headers are needed. The module also runs in a dedicated module worker for a responsive UI during longer simulations.

```js
import {browserPhysics} from '/physics/browserPhysics.js';

const config = {
  object: 'mug', goal: 'bowl', grip: 'precision', room: 'lab',
  mass: 0.38, friction: 0.12, seed: 7, distractors: 2,
};
const pick = await browserPhysics(config);
const open = await browserPhysics({...config, keep_open: true});
console.log(pick.summary, open.summary);
```

Use Kinetic's normalized Panda configuration with `standard`, `firm` or `precision` grip. Mass is in kilograms, friction is dimensionless, seed is an integer from 0 to 999, variation runs from 0 to 1 and the prop count runs from 0 to 4. Both directions, all three rooms, all three target shapes, all four goals and the built-in color palette are available. The gripper intervention holds each jaw target at 39 mm while preserving the seven arm commands.

## Observations and limits

The returned episode has the Studio JSON fields for playback, including per-frame poses, joint state, next action, contact forces and two 16 × 16 tactile maps. Poses use meters and XYZW quaternions. Each map stores newtons per cell and sums to its simulated fingertip force. Scene metadata includes camera calibration for a viewer. This module does not render RGB, depth or segmentation or create HDF5 files. The `size` field estimates the JSON payload in bytes. Motion is sampled at 20 Hz with 30 internal steps per sample. Room and color alter appearance only.

The test compares the native Python simulator against the single-threaded WASM runtime in Node on seven configurations. It checks the layout, phase schedule, commands, robot poses, object positions and all seven task criteria. Separate assertions test force conservation, repeated runs and the open-jaw intervention. The contact solver can amplify floating-point differences at a collision. In the initial comparison the largest coordinate discrepancy was 0.275 mm and the largest per-finger force discrepancy was 2.43 N, both on a dropped mug. These measurements describe this small sample only. A borderline grasp can change outcome across runtimes. All observations describe simulated bodies and contacts.

# Kinetic Studio

Kinetic is a local robotics simulator and data generator. The default scene is a seven-axis Franka Panda picking a red mug up by friction and placing it in a bowl. The arm has the initial object poses and follows a scripted inverse-kinematics plan. There are no trained policy weights, paid services or API keys.

## Browser edition

[Live Studio](https://rizamohamed-kinetic.static.hf.space/) · [Guide](https://rizamohamed.com/kinetic/docs/) · [Recording library](https://huggingface.co/datasets/rizamohamed/kinetic-episodes)

Browser simulations run on the visitor’s computer. Use WebGL 2 for interactive scenes. The WASM engine computes new Panda trajectories. Secondary robots play stored recordings, and the plane and layer photo tools use browser-local inputs. Each tab keeps the last twelve simulated trajectories until reload.

To rebuild the static distribution, use Python 3.12 and Node 24 with a working MuJoCo graphics context. The first build renders and verifies the twelve camera recordings. The generated folder is `.derived/browser`. Serve it at the origin root so the physics and camera paths resolve.

```sh
make setup
make browser
make serve-browser
```

From another terminal run `make check-browser` with Chrome installed. The test checks grip outcomes, replay identity, image downloads, camera sheets, CSV counts and documentation. To refresh episodes after changing the physics, run `.runtime/bin/python tools/episode_pack.py` before the build.

## Run it

On macOS, open [Launch.command](Launch.command). If the desktop blocks a downloaded launcher, run `bash Launch.command` from this directory in Terminal. The launcher uses uv or Python 3.12, installs pinned dependencies inside `.runtime` on first use, then opens a loopback web server. Subsequent launches use that environment offline. Ctrl+C in its terminal stops the server.

For manual setup on macOS or a machine with a working MuJoCo graphics context, the equivalent commands are below. The optional Rapid and Sprint CPU renderers need a C++17 compiler. The Five planes renderer and all physics tasks work without it.

```sh
uv venv --python 3.12 .runtime
uv pip install --python .runtime/bin/python -r requirements.txt
.runtime/bin/python predictor/rapid.py
.runtime/bin/python predictor/handheld.py
.runtime/bin/python server.py --open
```

A browser with WebGL 2 can display the orbit view. A GPU is useful for the interactive display and MuJoCo camera rendering. Dynamics and the photo predictors run on the CPU. No browser session or cloud storage is required.

## Try the demo

* Start with **Play**. Drag the 3D view to orbit or use the scroll wheel to zoom. Scrub the timeline or use the left and right arrow keys. The route button draws the tool trajectory. The 3D view uses the recorded poses with separate visual materials and scenery.
* Choose **Front RGB**, **Wrist RGB**, **Depth** or **Masks** to inspect the recorded streams. These are display previews. The HDF5 recording preserves full-resolution arrays, camera calibration, metric depth and instance labels. The local Mac graphics driver warned about limited OpenGL depth precision, so treat depth as simulated floating-point values.
* On **Telemetry**, use the units button to switch between per-cell normal force and estimated mean pressure. The contact solver distributes individual normal forces over a 16 × 16 grid on each 17 × 18 mm pad. Each cell measures about 1.195 mm². The estimate assumes a uniform load within that cell. There is no physical sensor calibration.
* In **Checks**, use **Replay commands** or **Hold gripper open** to start a new physical rollout. The simulation knows the complete initial state, camera, geometry and command sequence. The latter option holds both jaws open. Both saved demo results are available in **Episodes**. Read [the paired measurements](demo/comparison.json) and the [dynamics and grasp checks](studio_engine/README.md).
* Select **Local CPU** or **Checks → View test runs** to inspect aggregate results. Under **Robots**, the SO-101, differential-drive rover and simplified biped have dedicated tasks, actions and datasets. Import a self-contained GLB or a URDF with primitive geometry for a visual preview at its default pose. External mesh references are omitted. Custom robot dynamics are outside this viewer.
* In **Predict**, select a still image to generate a local 81-frame camera move. A virtual lens and a depth approximation warp the image. Choose **Sprint CPU** to use the three-plane handheld renderer from the 128 × 128 benchmark with six CPU workers. The studio generates a virtual path and assumes a lens for your image. The benchmark supplies its own poses and intrinsics, and uses a separate renderer for synthetic outdoor paths. Download the individual PNGs and camera path. Revealed areas are filled from existing colors. This tool does not infer independent object actions from a photo.

## Generate episodes

Choose **Examples** or write one English pick-and-place instruction. The parser is a finite grammar. It recognizes mugs, blocks and cylinders, one bowl, tray, bin or fixed pedestal, twelve colors, a transfer direction, extra props, mass and friction. It recognizes kitchens, laboratories and warehouses. The work surface and surrounding decor change between rooms. The physics is the same on the tabletop. Unsupported details can be ignored, so check the parsed object chips and control values before generating.

- “Place the red mug in a white bowl in the kitchen.”
- “Move a blue cylinder into the orange bin from right to left in a warehouse.”
- “Stack a yellow block on a black pedestal in a lab with three extra props.”
- “Put a green mug weighing 420 g into a white bowl with friction 0.15.” Low friction can cause a failed attempt.

The default Panda run records 169 samples at 20 Hz, including both endpoints of an 8.4-second trajectory. The GUI allows batches of up to 12 successive seeds. A full camera recording can occupy 50–70 MB. The local server stores episodes and job manifests under `runs/` in this folder. Close the app before moving that directory. Local images used in **Predict** are represented in the saved output frames.

### Grip plans

Open **Physics → Grip plan** and switch to **Firm** to try a slower transfer with more jaw preload. The CLI equivalent is `--grip firm`. This records 225 samples over 11.2 seconds. The same 1,000 heavy and slippery trials improved from 789 successes on Standard to 999 on Firm. On [1,000 additional stress layouts](control_lab/results/heldout.csv) that were set aside from controller design, Standard passed 775 and Firm passed 998. Both are deterministic simulations. A cylinder still slipped in seed 100425. Some simulated jaws moved faster than the commanded rate during contact transients. These settings are for the supplied virtual robot only. See the [paired results and limitations](control_lab/README.md).

[The memory viewer](memory_lab/viewer.html#touch) tests the original controller. Switch between a standard mug and a heavy, slippery one to compare forecasts using a static map or the commanded grasp, then see how force feedback updates the result after the move.

### Export

**HDF5** includes joints, next joint and gripper targets, contact grids, poses, planned controls, camera arrays, labels and validation. Pose arrays use metres and quaternion XYZW. **LeRobot v3** is available for Panda trajectories, with RGB, wrist RGB, depth, state, action, object and goal poses, normalized contact maps in newtons and success flags. Raw HDF5 retains the full set of streams. See [LeRobot loader instructions](lerobot_agent/README.md). The archive can include the current run, the latest generated batch or just its passing episodes. Failed episodes remain available for diagnosis.

### Batch CLI

Run commands here with the configured environment. For a large run, check free storage or add `--physics-only` to skip images.

```sh
.runtime/bin/python batch.py --prompt "Place the blue block in the tray in a lab" --seed 20 --count 4 --output cube-set --lerobot --successful-only
.runtime/bin/python -m robots_lab generate mobile --seed 7 --out mobile.h5
.runtime/bin/python -m robots_lab verify mobile.h5
```

## Evidence

Under **Local CPU**, open **MemoBench · 360 clips** for the full camera prediction comparison. The report includes compressed playback of the reference and Sprint prediction, plus individual frame metrics. The separate MemoBench code kit contains all scores and reproduction commands. Reference data come from [MemoBench](https://huggingface.co/datasets/tonyc54/MemoBench). See the [dataset notice](licenses/MemoBench-LICENSE.md).


- Across 1,000 seeded layouts, the Panda passed all seven placement checks on [1,000 standard trials](tests/standard.csv) and [789 stress trials](tests/stress.csv). Standard masses were 40–140 g with friction 0.8–1.8. Stress trials reused those layouts at 180–450 g with friction 0.1–0.65. The three original movable objects and bowl, bin and tray were cycled in both directions with zero to four distractors. These physics-only trials omit camera encoding. They measure a simulator with known poses and controlled variation. Physical hardware performance is unknown.
- In the paired red mug demonstration the open gripper completely missed the object while achieving 26.83 dB against the successful video. Repeating the starting image scored 18.57 dB. These use pooled RGB error over the subsequent 168 frames. Read [the full comparison](demo/comparison.json).
- The [memory viewer](memory_lab/viewer.html) and [experiment](memory_lab/README.md) compare point-cloud projections on 24 seeded scenes. Earlier calibrated RGB-D views cut pooled error by a factor of 7.07. After an unseen pick and place the error in the original and final object regions grew by a factor of 2.11. A strong score on the background can hide the wrong object state.
- The [three other robots](robots_lab/README.md) each ran a separate 100-seed sweep, with their own success criteria and traces. The tasks use different mechanisms. None learned a policy.

The robot, revisit and control tests are independent local experiments. They do not reproduce another system’s private trials. The separate MemoBench package measures camera-conditioned view synthesis on the public benchmark.

### Reproduction

```sh
.runtime/bin/python -m unittest test_workflow -v
STUDIO_TEST_RGB=1 .runtime/bin/python -m unittest studio_engine.test_engine -v
.runtime/bin/python trials.py --out rerun
.runtime/bin/python trials.py --stress --out rerun
.runtime/bin/python -m robots_lab sweep --first 10001 --count 100 --csv rerun/other-robots.csv
```

[Source for the task parser](prompt.py) · [Engine](studio_engine/engine.py) · [Robot asset notices](studio_engine/NOTICES.md) · [Frontend dependency licenses](licenses) · [Export dependencies](lerobot_agent/THIRD_PARTY.md). The prebuilt frontend needs no JavaScript toolchain. To rebuild from `websrc`, run `npm ci` followed by `sh build.sh` there.

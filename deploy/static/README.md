---
title: Kinetic Studio
emoji: 🦾
colorFrom: indigo
colorTo: gray
sdk: static
thumbnail: https://huggingface.co/spaces/rizamohamed/kinetic/resolve/main/preview.png
app_file: index.html
license: mit
short_description: Run a trained rover or simulate a Panda grasp in MuJoCo.
models:
- rizamohamed/kinetic-rl
- rizamohamed/kinetic-parallax
- rizamohamed/kinetic-sprint
- rizamohamed/kinetic-so101
- rizamohamed/kinetic-lidar
- rizamohamed/kinetic-workstation
datasets:
- rizamohamed/kinetic-episodes
tags:
- robotics
- mujoco
- simulation
- webassembly
- reinforcement-learning
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="../../web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic studio</h1>
<p align="center">Test a rover and a robot arm in your browser.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://rizamohamed-kinetic.static.hf.space/">full screen</a> ·
  <a href="https://rizamohamed-kinetic.static.hf.space/results.html">results</a> ·
  <a href="https://huggingface.co/datasets/rizamohamed/kinetic-episodes">episodes</a> ·
  <a href="https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6">models</a>
</p>

## Can the rover park in six seconds?

[**Run the rover in your browser**](https://rizamohamed-kinetic.static.hf.space/rl/index.html) · [Download the policies](https://huggingface.co/rizamohamed/kinetic-rl) · [Source](https://github.com/rizamohamedt/kinetic/tree/main/rl)

Change the starting angle or move the dock. Press **Run simulation** to load eight learned coefficients from the Hub and run all three controllers in MuJoCo. Choose **Tuned** to see how a faster script compares. Save the paths to inspect every action.

## Can the Panda lift the mug?

Choose **Checks → Compare grips** to try three controllers on the same object. Then **Hold gripper open** and scrub across the lift. The arm follows its plan even as the object stays on the table.

* The Panda uses MuJoCo WebAssembly and known poses. WebGL 2 displays the new trajectories. Use seeds 0–999 and generate up to three at once. The last twelve runs stay in memory until reload.
* **Episodes** contains twelve prerecorded simulations, including the SO-101, rover and biped. Download the original HDF5 files for quantitative camera data. The JPEG sheets are previews.
* **Export** saves the selected trajectory as JSON. **Predict** makes a camera sweep from a local photo with a simple plane or depth layers. The browser renderers are separate from the five downloadable model packages.

All simulations and local photo processing run on the visitor’s device. The measurements describe these simulated tasks and datasets. They do not establish real-world robot safety or performance.

Original code is MIT licensed. See the [physics notices](https://huggingface.co/spaces/rizamohamed/kinetic/blob/main/physics/NOTICE.md), [model notes](https://huggingface.co/spaces/rizamohamed/kinetic/blob/main/licenses/panda.md) and [bundled licenses](https://huggingface.co/spaces/rizamohamed/kinetic/tree/main/licenses) for upstream terms.

# Kinetic browser physics notices

The [MuJoCo JavaScript bindings](https://www.npmjs.com/package/@mujoco/mujoco/v/4.2.0) and WebAssembly engine in `mujoco.js` and `mujoco.wasm` are the unmodified, single-threaded distribution of Google DeepMind's MuJoCo 4.2.0 under Apache License 2.0 in `MuJoCo-LICENSE`. The same-version Python distribution provides the accompanying upstream third-party notices in `MuJoCo-LICENSES_THIRD_PARTY.md`, including notices for components specific to that distribution.

The embedded Panda collision assets and XML derive from [MuJoCo Menagerie's Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda) under Apache License 2.0 in `Panda-LICENSE`. The source model derives from Franka ROS. The collision meshes are unchanged. Kinetic's generated model removes the visual meshes and modifies the tool center, contact pads, servo gains, gravity compensation and jaw actuation. It adds table geometry, a movable target, a fixed goal and optional distractors.

Kinetic's browser controller and rollout code are covered by the project license in `LICENSE`.

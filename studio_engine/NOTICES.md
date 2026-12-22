# Model and software notices

The Panda model and meshes in `panda/` come from the [Franka Emika Panda package in Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda). Its [Apache License 2.0](panda/LICENSE) accompanies the assets. The upstream package describes its derivation from the Franka ROS model.

The bundled `panda.xml` and mesh files retain their original contents. [world.py](world.py) changes the in-memory model to add the tool centre, replace the contact pads, tune joint servos, compensate gravity and control the two jaws independently. [robot_glb.py](robot_glb.py) converts the visual meshes to link-local geometry, groups them by material and supplies new material parameters for the GLB viewer. Keep the model license with any copy of the derived GLB.

Python dependencies are installed separately. The engine uses [MuJoCo](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) under Apache-2.0, [h5py](https://github.com/h5py/h5py/blob/master/LICENSE) under BSD-3-Clause and [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) under its BSD-style license with additional notices for bundled components. The pinned package distributions contain their full license texts.

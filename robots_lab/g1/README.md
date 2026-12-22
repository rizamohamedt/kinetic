# G1 balance after a push

A 29-actuator Unitree G1 stands on a plane in MuJoCo 4.2.0. Each trial starts from the model's stand keyframe. At one second a horizontal force acts on the pelvis for 100 ms. The feedback controller uses simulated base velocity to adjust both ankles, with gain 0.1 and a 0.22 radian limit. It has access to simulator state.

| Pushes at eight headings | Stand pose | Ankle feedback |
|---|---:|---:|
| 10, 30, 60, 100 N | 28/32 | 31/32 |
| 50, 75, 90, 110 N at headings shifted by 22.5° | 26/32 | 28/32 |

We explored gains on the original 100 N cases. The offset grid uses the chosen gain unchanged. Both unperturbed controls passed. Across four seconds the pelvis must stay at least 0.6 m high, tilt less than 35° and finish with speed below 0.1 m/s. [Every trial](standing.csv) includes the failures. This test covers standing balance only. It provides no walking, fall recovery or physical deployment result.

Use Python 3.12 with the repository requirements. Obtain [the G1 folder and meshes](https://github.com/google-deepmind/mujoco_menagerie/tree/a1fdbbd299fac0ac63c22b273f7eda270aed728b/unitree_g1) under the upstream license. From the repository root run `python robots_lab/g1/standing.py /path/to/unitree_g1`. No robot connection is used.

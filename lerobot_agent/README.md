# Export Panda rollouts to LeRobot v3

Run these commands from the directory containing `lerobot_agent/`. Replace the example filenames with your HDF5 recordings.

```sh
python -m pip install -r lerobot_agent/requirements.txt
python -m lerobot_agent episode-01.h5 episode-02.h5 --output panda_data
```

The Python API returns the dataset directory. It accepts an ordered iterable of paths. Each file becomes one episode, including any failed attempts in the list. Use a new or empty destination. Episodes must share a positive integer frame rate and image dimensions. Each trajectory starts at zero seconds.

```python
from pathlib import Path
from lerobot_agent import export

root = export([Path("episode-01.h5"), Path("episode-02.h5")], Path("panda_data"))
```

## Load a local dataset

Install `lerobot[dataset]==0.7.1` in the environment used to read the dataset. The exporter itself uses only the four libraries in `requirements.txt`. The following example reads only local files.

```python
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("local/panda", root="panda_data", depth_output_unit="m", video_backend="pyav")
frame = dataset[0]
print(frame["task"], frame["observation.state"], frame["action"])
print(frame["observation.images.front"].shape)
```

## Frame contents

| Field | Value |
| --- | --- |
| `observation.state` | Seven arm joint angles in radians, then left and right finger displacement in metres |
| `action` | Nine absolute joint targets for the next control interval, in the same order and units |
| `observation.velocity` | Corresponding velocities in rad/s and m/s |
| `observation.tcp`, `observation.object_pose`, `observation.goal_pose` | XYZ in metres and quaternion XYZW |
| `observation.force` | Left and right contact force in newtons |
| `observation.tactile` | Two 16 × 16 contact maps, left then right, in newtons per cell |
| `observation.images.front` | RGB PNG stored in the frame row. LeRobot reads it as 3 × H × W with values from 0 to 1 |
| `observation.images.wrist` | A second RGB image when all selected episodes include wrist recordings |
| `observation.images.front_depth` | Float32 TIFF in metres, read as 1 × H × W. Request `depth_output_unit="m"` to keep metres. LeRobot 0.7.1 defaults to millimetres |
| `phase_index` | Index into the episode's `phases` list |
| `next.done`, `next.success` | End of episode and successful final frame |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | Episode seconds, local frame, episode, global frame and task indices, all zero-based |

The original HDF5 files retain segmentation IDs, distractor poses, all link transforms and scene configuration. Choose only the RGB key for policies expecting three-channel images. Depth needs a policy that can handle one-channel inputs. The exporter preserves joint targets exactly as logged.

[LeRobotDataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) stores frame rows in Parquet. Images are embedded directly in each row. The exporter keeps episodes intact when starting a new shard near 100 MB. Episode metadata includes global frame boundaries, success, seed, phase names and per-feature statistics. The task table stores each distinct prompt once, in order of first use. For an empty prompt, the exporter builds a task label from the configured object, goal and colors and sets `derived_task` to true in the episode table. All supplied episodes are in the train split.

Numeric statistics use all frames. RGB and depth statistics use a regular grid of up to 64 × 64 pixels on each frame. The exporter pools means and variances across episodes and reports approximate percentiles as frame-count-weighted averages of episode percentiles.

Run `python lerobot_agent/test_export.py` for the local round trip with generated HDF5 inputs. Passing `--official` also checks the data with LeRobot's loader, including temporal windows, terminal padding and depth units.

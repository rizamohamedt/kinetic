<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="../web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic models</h1>
<p align="center">Run two learned policies and five geometric predictors on a CPU.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed-kinetic.static.hf.space/results.html">results</a> ·
  <a href="https://huggingface.co/datasets/rizamohamed/kinetic-episodes">episodes</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/#models">models</a>
</p>

For reinforcement learning, [run the rover](https://rizamohamed-kinetic.static.hf.space/rl/index.html), [download the trained policies](https://huggingface.co/rizamohamed/kinetic-rl) or [open the notebook](https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/rl/try_kinetic.ipynb).

## Camera predictors

Each recipe selects the actual implementation used in its evaluation. The build places the files in a flat directory, then tests the folder in isolation. No checkpoint, dataset or sibling repository is required to run a demo.

```sh
make setup
make models
.runtime/bin/python .derived/models/kinetic-sprint/run.py --demo --output .derived/test.npy
```

| Download | Local card | Conditioning signal | Output convention |
|---|---|---|---|
| [Parallax](https://huggingface.co/rizamohamed/kinetic-parallax) | [Inputs](kinetic-parallax/README.md) | Prescribed camera | BGR |
| [Sprint](https://huggingface.co/rizamohamed/kinetic-sprint) | [Inputs](kinetic-sprint/README.md) | Prescribed camera | BGR |
| [SO-101](https://huggingface.co/rizamohamed/kinetic-so101) | [Inputs](kinetic-so101/README.md) | Recorded commands | RGB |
| [Workstation](https://huggingface.co/rizamohamed/kinetic-workstation) | [Inputs](kinetic-workstation/README.md) | Camera, gravity, time | RGB |
| [LiDAR](https://huggingface.co/rizamohamed/kinetic-lidar) | [Inputs](kinetic-lidar/README.md) | Camera, initial depth, time | RGB |

The local [Python API](../docs/api.md) always uses RGB. The standalone CLI uses the original dataset convention specified on each card. Do not swap the axes of the camera transforms to compensate for a color error.

The [builder](../tools/models.py) reads `files.txt` and the local entry point for each model. It stages only those sources, the project license, the mark and numerical evidence. `manifest.json` covers every supplied file except itself. [Hub synchronization](../tools/hub_publish.py) is separate, opt-in and rejects an account mismatch or a different existing repository.

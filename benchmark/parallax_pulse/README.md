# Parallax Pulse at 128 × 128

[Download the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-pulse.zip?download=true) · [Paired scores and prediction hashes](scores.csv) · [Training IDs](train_ids.txt) · [Evaluation IDs](eval_ids.txt)

## Real MemoBench

Pulse reached **0.66897 SSIM** on the same 84 real clips excluded from fitting. It improved 55 of 84 clips over Fusion. Mean SSIM increased by 0.00252, with a paired 95% percentile interval of 0.00131 to 0.00375 from 20,000 bootstrap resamples of clips.

| Model | SSIM, all 81 frames | SSIM, 80 predicted frames | PSNR, all 81 frames |
|---|---:|---:|---:|
| [Fusion](../parallax_fusion) | 0.66645 | 0.66228 | 20.077 dB |
| Pulse | **0.66897** | **0.66483** | **20.107 dB** |

The 81-frame score includes the supplied first image. We sample frames evenly across each source video, resize to 128 × 128 with area interpolation and compute grayscale SSIM. Each clip receives equal weight. The CSV contains the SHA-256 hash of each sequence of uncompressed uint8 BGR predictions.

The 80 training clips include all clips used to fit the underlying models. We froze Pulse before scoring it on the other 84 clips. Earlier experiments evaluated this collection and used other splits. Scenes may overlap. A direct comparison with another system requires matching clip IDs, inputs, frame selection and scoring.

## How it works

Pulse takes one 128 × 128 BGR image, the complete sequence of camera-to-world matrices and pixel intrinsics. It has no access to later images or clip IDs at inference. It builds on [Fusion](../parallax_fusion), using 18 additional camera networks and a pixelwise detail network.

- Two groups of five networks use camera motion over several time windows to predict translation, scale, shear and rotation corrections.
- Two groups of four networks learn perspective terms from differentiable reprojection. One group also uses rotation and translation statistics across the trajectory to estimate scale. The correction fades near rest and shuts off outside the supported range of camera motion.
- The detail network compares seven depth projections of the supplied image. It blends fine and coarse detail into the rendered view at 35% strength. It skips large turns where the original image provides little coverage.

We used four folds within the 80 training clips to compare camera corrections and detail settings. The underlying Motion renderer stayed fixed and had already used 44 of those 80 clips. These development checks guided model selection. Only the separate 84 clips contribute to the table above.

## Reproduce

Use Python 3.12 from the repository root in a scratch checkout. Evaluation replaces scores.csv.

```sh
python -m pip install -r benchmark/requirements.txt
python -m unittest benchmark.parallax_pulse.test_model
python benchmark/download.py --part Real --raw .derived/raw
python -m benchmark.adaptive.prepare .derived/raw .derived/square
python -m benchmark.parallax_pulse.evaluate .derived/square
```

To retrain, install PyTorch 2.16.0 and use a new output directory. The training script checks that both ID lists match Fusion and links only the 80 training clips. It refits Fusion and then fits Pulse. Allow several GB of RAM and disk for intermediate arrays. Results can vary by platform and library version.

```sh
python -m benchmark.parallax_pulse.train .derived/square .derived/pulse
```

To score the new weights in a scratch checkout, copy camera.npz and post.npz from the output directory to benchmark/parallax_fusion and pulse.npz and detail.npz to benchmark/parallax_pulse. Repeat the evaluation command. The bundled hashes describe the released model.

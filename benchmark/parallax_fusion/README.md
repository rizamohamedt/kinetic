# Parallax Fusion at 128 × 128

[Download the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-fusion.zip?download=true) · [Paired scores and prediction hashes](scores.csv) · [Training IDs](train_ids.txt) · [Evaluation IDs](eval_ids.txt)

Fusion predicts a camera sweep from the first BGR image, camera-to-world poses and pixel intrinsics. Four families of networks estimate camera drift. A second network adjusts fine detail using the local contrast and agreement between two depth projections.

## Real MemoBench

On the same 84 clips excluded from fitting, Fusion improved SSIM on **56 of 84** clips. Mean SSIM increased by **0.00596**. The paired 95% percentile interval for the increase was 0.00354 to 0.00855 across 20,000 bootstrap resamples of clips.

| Model | SSIM, 81 frames | SSIM, 80 predicted frames | PSNR, 81 frames |
|---|---:|---:|---:|
| [Align](../parallax_align) | 0.66049 | 0.65624 | 20.007 dB |
| Fusion | **0.66645** | **0.66228** | **20.077 dB** |

The first column includes the supplied image. We sample 81 frames evenly across each original video, resize to 128 × 128 using area interpolation and compute grayscale SSIM per frame. Each clip has equal weight. The CSV hashes cover the full sequence of predicted uint8 BGR frames before video compression.

The split follows Align. Its 80 training clips include the 44 used to fit the underlying [Motion](../parallax_motion) renderer. No weights in Fusion were fitted on the other 84 clips. Earlier experiments evaluated this collection and separate cross-validation models used other splits. Clips can share scenes. This is a within-benchmark comparison with Align. It does not establish a result on a previously untouched dataset or a head-to-head win over another system.

## Training

The camera models learn six affine corrections from 19,833 pairs. Three families also optimize SSIM on reprojected patches. We average four seeds per family and mix their predictions with weights 0.35, 0.35, 0.20 and 0.10. The renderer receives the adjusted intrinsics. The second network estimates eight weights per pixel for blending detail from the render and first image. Its inputs come from camera models trained on three of four folds within the 80 clips, with Motion fixed. We use 77% of its estimated change, interpolating between the half and full strengths tested on training folds.

## Reproduce

Use Python 3.12 from the repository root in a scratch checkout. Evaluation replaces scores.csv. The predictor accepts a single image and the camera parameters. Only the scorer reads later reference images during evaluation.

```sh
python -m pip install -r benchmark/requirements.txt
python -m unittest benchmark.parallax_fusion.test_model
python benchmark/download.py --part Real --raw .derived/raw
python -m benchmark.adaptive.prepare .derived/raw .derived/square
python -m benchmark.parallax_fusion.evaluate .derived/square
```

To retrain, install PyTorch 2.16.0 and use a fresh output directory. The training script links only the allowlisted input files. Intermediate arrays require several GB of disk and memory. Results can vary with hardware and library versions. To evaluate new weights in the scratch checkout, copy camera.npz and post.npz from the output directory into benchmark/parallax_fusion and repeat evaluation.

```sh
python -m benchmark.parallax_fusion.train .derived/square .derived/fusion
```

# Parallax Motion at 128 × 128

[Download the CPU model and demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-motion.zip?download=true) · [All scores and prediction hashes](scores.csv)

Camera translation from a single camera can be uncertain. Motion makes two predictions from the same first image and pose sequence. One uses [Parallax v2](../parallax_v2) and the other retains 55% of the estimated translation. Both keep the same rotations and intrinsics. A 345-parameter neural network decides how to combine the differences between the views and adjust detail at three scales. It uses local contrast, position and camera motion.

## Real MemoBench results

| Clips | Adaptive SSIM | Motion SSIM | Motion without frame zero | Adaptive PSNR | Motion PSNR |
|---|---:|---:|---:|---:|---:|
| 44 used for fitting | 0.65332 | 0.65611 | 0.65181 | 20.732 | 20.770 |
| 120 outside fitting | 0.64622 | 0.64647 | 0.64205 | 19.978 | 19.992 |
| All 164 | 0.64813 | 0.64905 | 0.64467 | 20.180 | 20.201 |

The gain outside fitting was small. Motion improved SSIM on 55 of 120 clips. The mean change was +0.00024, with a paired 95% interval from −0.00128 to +0.00184 using 20,000 bootstrap samples of clips. This comparison does not establish a reliable advantage over [Adaptive](../adaptive).

The first version using 12 development clips scored 0.64741 across the full collection. For this revision we added 32 clips drawn with NumPy seed 1909. The development column marks all 44 clips used for the new fit. The other 120 were outside this fit, though earlier experiments were evaluated on the full benchmark and clips can share scenes. The full mean includes training clips.

For each clip the predictor receives one 128 × 128 BGR image, the full camera path and intrinsics. We use 81 frames including the input, uniformly sampled with rounded indices. OpenCV area-resizes the decoded originals directly to 128 × 128. We average [MemoBench grayscale SSIM](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/automated/metrics/reference_fidelity.py#L33-L48) over frames and then clips with equal weight. PSNR uses RGB and is given in dB. The renderer cannot observe surfaces outside the first view or recover unobserved object changes.

## Reproduce

From a fresh checkout with Python 3.12, run the following commands. The evaluator writes scores.csv and compares with the archived Adaptive scores. SHA-256 covers contiguous uint8 BGR bytes before video encoding.

```sh
python -m pip install -r benchmark/requirements.txt
python -m unittest benchmark.parallax_motion.test_model
python benchmark/download.py --part Real --raw .derived/raw
python -m benchmark.adaptive.prepare .derived/raw .derived/square
python -m benchmark.parallax_motion.evaluate .derived/square
```

To refit, install PyTorch 2.16.0 and run `python -m benchmark.parallax_motion.train .derived/square` before evaluation. This replaces motion.npz. Training samples 32 × 32 crops of odd-indexed frames from the fitting split. Results can vary by CPU and numerical libraries.

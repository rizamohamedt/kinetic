# Parallax Align at 128 × 128

[Download the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-align.zip?download=true) · [All 164 scores and prediction hashes](scores.csv) · [Four-fold results](cross_validation.csv)

Small errors in camera tracking shift the edges of objects when a camera returns to its starting view. Align estimates a correction from the camera path and passes the corrected projection to [Parallax Motion](../parallax_motion). Inference uses a single 128 × 128 BGR image, camera-to-world matrices and intrinsics. It never uses later images, filenames or clip IDs.

## Real MemoBench

| Clips | Motion SSIM | Align SSIM | Align excluding frame zero | Motion PSNR | Align PSNR |
|---|---:|---:|---:|---:|---:|
| 84 outside fitting | 0.65081 | **0.66049** | 0.65624 | 19.859 | 20.007 |
| 80 used for fitting | 0.64721 | 0.68351 | 0.67955 | 20.560 | 21.035 |
| All 164 including training clips | 0.64905 | 0.67172 | 0.66761 | 20.201 | 20.508 |

Align improved 61 of the 84 clips outside fitting. The average paired increase was 0.00967 SSIM, with a percentile 95% interval of 0.00623 to 0.01333 based on 20,000 bootstrap resamples of clips. The 80 training clips include Motion’s original 44 plus 36 selected with seed 2026. In scores.csv, development equals 1 for these 80 clips.

We evaluated prior variants on this collection. Clips can share scenes. These are within-benchmark results. The 0.67172 mean includes training data and cannot establish superiority over another model on unseen video.

### Four-fold check

To isolate the contribution of the camera correction, we replaced Motion with the fixed [v2 renderer](../parallax_v2), which has no trained weights. We partitioned the ordered 164 clips by row number modulo four, starting at zero. For each fold we trained the correction on the other 123 clips and predicted the remaining 41. This avoids using Motion weights fitted on some of those clips. Earlier work on v2 used the benchmark for development.

Across all 164 out-of-fold predictions, SSIM rose from **0.64769 to 0.65808**. It improved on 120 clips. The paired 95% interval for the change was 0.00723 to 0.01363. This test uses four separately fitted models and a different base renderer from the downloadable package.

### Method

During training, we reproject nearby views with a plane and fit affine and translation corrections using OpenCV enhanced correlation coefficient alignment. We keep the best of the two fits and identity by grayscale SSIM. The training set provides 19,833 pairs across the 80 clips. Five networks learn six affine parameters from relative pose, displacement and local changes in motion. Each has two hidden layers with 96 and 64 units. We average the models and their horizontally mirrored predictions.

During inference the correction fades near zero displacement. It turns off when the estimated shift exceeds 42 pixels or the camera forward-axis dot product falls below 0.75. This prevents extrapolation to extreme turns. The model cannot reconstruct unseen objects or determine how an object changed while out of view.

We score 81 uniformly sampled frames per clip, including the supplied image. Each original frame is resized directly to 128 × 128 using area interpolation. We average [MemoBench grayscale SSIM and color PSNR](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/automated/metrics/reference_fidelity.py#L26-L48) over frames, then clips. PSNR is in dB. SHA-256 covers contiguous uint8 BGR frames before video encoding.

## Reproduce

From the repository root with Python 3.12, run these commands in a scratch checkout. Evaluation replaces the corresponding CSV.

```sh
python -m pip install -r benchmark/requirements.txt
python -m unittest benchmark.parallax_align.test_model
python benchmark/download.py --part Real --raw .derived/raw
python -m benchmark.adaptive.prepare .derived/raw .derived/square
python -m benchmark.parallax_align.evaluate .derived/square
```

For training, install PyTorch 2.16.0. The first command replaces align.npz. Cross-validation creates four separate weights files. Training can vary by platform and OpenCV version.

```sh
python -m benchmark.parallax_align.train .derived/square
python -m benchmark.parallax_align.train .derived/square --cross
python -m benchmark.parallax_align.cross_validate .derived/square
```

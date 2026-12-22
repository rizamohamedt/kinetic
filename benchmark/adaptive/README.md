# Adaptive detail for handheld video

A small neural network adjusts detail at three spatial scales in [Parallax v2](../parallax_v2). It predicts gains from local contrast and camera motion. It receives the first BGR image, the complete camera path and intrinsics. The network has 163 parameters. Inference uses NumPy and OpenCV on a CPU.

| MemoBench real clips | v2 SSIM | Adaptive SSIM | v2 PSNR | Adaptive PSNR |
|---|---:|---:|---:|---:|
| 12 used for fitting | 0.74588 | 0.74664 | 23.129 | 23.100 |
| 152 outside fitting | 0.63993 | 0.64035 | 19.999 | 19.950 |
| All 164 | 0.64769 | 0.64813 | 20.228 | 20.180 |

Each [clip](scores.csv) has equal weight. At 128 × 128, 90 of the 152 clips outside training improved in SSIM. Mean change was +0.000416 with a paired 95% interval of +0.000070 to +0.000771 from 20,000 clip bootstrap draws. Excluding the supplied frame, mean SSIM on those 152 clips rose from 0.63543 to 0.63586. The full score includes all 81 frames. Higher SSIM came with slightly worse PSNR in dB. The default renderer stays unchanged.

Earlier versions were evaluated on the whole release. Clips can share scenes. This is a within-benchmark study, with no independent camera collection or direct competitor run. The square model cannot be used to claim a gain at 640 × 360.

## Reproduce

From the repository root with Python 3.12, use the [MemoBench](https://huggingface.co/datasets/tonyc54/MemoBench) real release. The cache contains reference images for scoring. The predictor only receives frame zero and camera data.

```sh
python -m pip install -r benchmark/requirements.txt
python -m unittest benchmark.adaptive.test_model
python benchmark/download.py --part Real --raw .derived/raw
python -m benchmark.adaptive.prepare .derived/raw .derived/square
python -m benchmark.adaptive.evaluate .derived/square
```

To refit, install PyTorch 2.16.0 and run `python -m benchmark.adaptive.train .derived/square` before evaluation. Training replaces the bundled weights. Evaluation replaces scores.csv. Use a scratch checkout. The optimizer samples 32-pixel crops from the 960 future frames of the same 12 development clips. Training minimizes local SSIM loss with a squared pixel error term and a penalty on extreme gains. Training results can vary with CPU libraries.

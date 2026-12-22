# Parallax Detail

[Download for CPU](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-detail.zip?download=true) · [Clip scores and pixel hashes](scores.csv) · [Model](model.py)

Parallax Detail renders a native 640 × 360 view from one BGR image, the complete camera trajectory and pixel intrinsics. It retains more texture when motion is small. Compared with [Parallax v2](../parallax_v2), the residual blur drops from 0.85 to 0.65 pixels, the maximum residual weight rises from 0.85 to 0.95 and its uncertainty scale rises from 1.2 to 1.4. Large movements and newly visible objects remain difficult. The renderer ignores text and never sees future RGB frames.

## Real MemoBench results

| Clips | Repeat SSIM | v2 SSIM | Detail SSIM | Detail excluding frame zero | v2 PSNR | Detail PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 12 development | 0.63043 | 0.79246 | 0.79397 | 0.79139 | 22.291 | 22.344 |
| 152 outside tuning | 0.58289 | 0.72973 | 0.73069 | 0.72732 | 19.447 | 19.484 |
| All 164 | 0.58637 | 0.73432 | **0.73532** | **0.73201** | 19.655 | **19.693** |

We selected parameters using frames 1, 4, …, 79 of the same 12 development clips as v2. On the other 152, 88 improved in SSIM. The mean paired gain was 0.00095 with a 95% interval of 0.00055 to 0.00137 from 20,000 bootstrap resamples of clips. Earlier models saw evaluation results for this collection and some clips share scenes.

We used the [164 real videos](https://huggingface.co/datasets/tonyc54/MemoBench) and camera-conditioned inputs. The [MemoBench ALL calculation](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/run_eval.py#L692-L719) pairs 81 output frames including frame zero with uniformly spaced source indices rounded to the nearest frame. Each decoded reference is area-resized to 640 × 360. We score raw predictions before encoding with the [grayscale SSIM and RGB PSNR functions](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/automated/metrics/reference_fidelity.py#L26-L48). The mean of the 164 four-decimal SSIM scores is 0.7353189. No LPIPS or other leaderboard metrics were evaluated.

[Syntheta reports](https://www.synthetaai.com/benchmarks.html) 0.668 with a 0.605 static control. Its scoring resolution and exact camera inputs are unspecified. MemoBench caps the long side at 640 by default and accepts smaller outputs. Scores depend on the image size. Our separate [128 × 128 experiment](../adaptive) scored 0.64813. No direct ranking follows from these results.

## Reproduce

Use a fresh checkout with Python 3.12. Evaluation writes scores.csv and reads the archived control columns from v2. The second argument to the evaluator is only for an existing 640 × 360 frame cache paired with the square pose cache.

```sh
python -m pip install -r benchmark/requirements.txt
python benchmark/download.py --part Real --raw .derived/real
python -m benchmark.detail.evaluate .derived/real
```

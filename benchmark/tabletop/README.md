# Tabletop experiment

The tabletop assumptions improved all three metrics on the twelve development clips. On the other 152 real clips, average revisit PSNR improved by **0.120 dB** while SSIM fell by **0.00153** and full-video PSNR fell by **0.074 dB**. The uncertainty intervals include zero for all three differences.

| Real clips | Count | SSIM | PSNR (dB) | Revisit PSNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Development | 12 | 0.74363 | 22.967 | 22.566 |
| Outside development | 152 | 0.63722 | 19.833 | 18.856 |
| All | 164 | 0.64501 | 20.063 | 19.127 |
| Parallax on all | 164 | 0.64611 | 20.103 | 18.963 |

## How it works

The [renderer](tabletop.py) extends [Real3](../research/real3.py) with three assumptions about tabletop footage.

- A small saturated or warm-colored object entering from the top may leave the scene. The renderer estimates the background by inpainting and gradually fades the patch toward that estimate.
- The lower image may show a nearby work surface. Its estimated inverse depth increases toward the bottom of the frame.
- A rolling shutter may record different image rows at slightly different poses. The approximation uses supplied camera velocities and assumes a top-to-bottom readout of one quarter of a time step.

The input is one 128 × 128 BGR image, the complete camera trajectory and the corresponding intrinsics. The first frame is preserved. No camera correction uses later images. The renderer can erase stationary objects, miss dark or muted foregrounds, distort a flat vertical backdrop or introduce shear. A strong result on a few scenes can outweigh losses elsewhere.

## Paired differences from Parallax

| Metric on 164 clips | Mean difference | Median difference | 95% bootstrap interval | Wins |
| --- | ---: | ---: | ---: | ---: |
| SSIM | −0.001101 | +0.000093 | [−0.002867, +0.000628] | 83 |
| PSNR | −0.040 dB | +0.002 dB | [−0.155, +0.078] | 88 |
| Revisit PSNR | +0.164 dB | +0.016 dB | [−0.009, +0.340] | 96 |

The [evaluation](evaluate.py) uses the same real clips and [native scoring protocol](../research/README.md) as Parallax. Each clip has equal weight. The development set is the original twelve real clips. The code was fixed before evaluation on the remaining clips. Earlier methods had already been scored on the entire release. The bootstrap draws 20,000 paired samples of whole clips with replacement. The intervals describe clip variation under this protocol and omit the effects of method selection.

[Frame scores](scores/frames.csv) · [Matched scores and output hashes](scores/clips.csv) · [Group results](scores/summary.json)

## Reproduce

Run from this directory. The offline verifier uses the Python standard library to check all frame reductions against the clip and summary records and compute the intervals. Regeneration requires the [parent requirements](../requirements.txt) and either the prepared cache or the raw release.

```sh
python3.12 -B verify.py
python3.12 -B -m pip install -r ../requirements.txt
python3.12 -B -m unittest -v test_tabletop
python3.12 -B evaluate.py --cache path/to/cache --development --out development
python3.12 -B evaluate.py --cache path/to/cache --out recomputed
diff -qr scores recomputed
```

For raw media, replace `--cache path/to/cache` with `--raw ../raw`. The recorded evaluation used the cache. Pixel hashes may change with different video decoders or numerical libraries.

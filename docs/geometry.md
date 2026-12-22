# Geometry of a single-view rollout

Every output pixel starts with a question. **Where would this target ray have landed in the first image?** Rotation alone gives one answer. Translation makes that answer depend on depth. The renderers differ in how they guess depth, how much they trust the result, and what they show where the first image supplies no color.

[Sprint](../benchmark/methods.py) gets one color image and a prescribed camera trajectory. Its scene representation consists of image pyramids, color statistics and geometric assumptions. No generated image is fed back as scene evidence. A camera that returns to its initial pose can get the initial image back exactly, even if an object in the recorded scene has changed. This distinction matters when interpreting a return score as evidence of memory.

## 1. The input contract

[Preparation](../benchmark/prepare.py) reads real MP4 frames and their camera sidecars, or synthetic RGB frames and cameras from a tar archive. It selects 81 positions, including both endpoints. For a stream of length $N$ the index of sample $i$ is

$$
k_i(N)=\operatorname{round}\left(\frac{i(N-1)}{80}\right),
\qquad i=0,\ldots,80.
$$

Use Python's ties-to-even rounding. Apply the rule separately to RGB, poses and time-varying intrinsics using their respective lengths. A single intrinsic matrix is repeated. Using RGB indices for all streams can silently shift the cameras.

The array named `rgb` contains OpenCV **BGR** bytes. Each 1920 × 1080 source image is area-resized to fill 128 × 128. The field of view stays intact and the horizontal and vertical pixel scales change independently. With original calibration $K^{\mathrm{src}}_i$, the prepared matrix is

$$
K_i=\operatorname{diag}(128/1920,\,128/1080,\,1)\,K^{\mathrm{src}}_i.
$$

The native kernels and [five-plane reference](../benchmark/real_plus.py) subtract 0.5 from both principal-point coordinates **after** resizing the calibration. Equations below use the effective matrix of the named renderer. The earlier [parallax control](../benchmark/parallax.py) uses the prepared principal point directly. Apply the offset only where that renderer does.

### Which code runs?

[Method dispatch](../benchmark/methods.py) uses [`is_sim`](../benchmark/forecast.py). A first camera matrix within absolute tolerance 0.1 of the identity in every entry takes the handheld route. Everything else takes the synthetic route. The [evaluator](../benchmark/evaluate.py) checks this against the release's clip naming convention. The renderer receives no filename. For an external trajectory the arbitrary choice of world origin can select the wrong renderer.

| Score column | Real camera path | Synthetic camera path |
|---|---|---|
| `frozen`, `thumbnail` | Repeat the input or a 16 × 9 low-pass copy after frame zero | Same |
| `rapid`, `rapid_calibrated` | [Rapid](../benchmark/rapid.cpp) with the supplied or corrected trajectory | Both use the supplied trajectory |
| `geometry` | [Parallax](../benchmark/parallax.py) | [Synthetic control](../benchmark/synthetic.py) |
| `calibrated` | Earlier [pose correction](../benchmark/calibrate.py) and parallax | [Orbit](../benchmark/orbit.py) |
| `sprint_v1` | Earlier correction and the original native fill | [Fast synthetic](../benchmark/fastsyn.cpp) |
| `sprint` | Refined correction and native three-plane rendering | Same fast synthetic output |
| `five_plane` | Refined correction and Python five-plane rendering | Same fast synthetic output |

The last three rows share the **same synthetic predictions**. Any difference in their full-set scores comes from the real split. The optional `depth` and `foreground_depth` controls use [frozen first-image depth estimates](../benchmark/estimate_depth.py) in separate paths. [`advanced.predict`](../benchmark/advanced.py) ignores its depth argument on real clips. Sprint itself reads neither estimated nor ground-truth depth.

## 2. From a target pixel to a source sample

Write each camera-to-world matrix as $[Q_i\mid o_i]$ with rotation $Q_i$ and camera center $o_i$ in world coordinates. The camera axes point right, down and forward. For the target pixel $p=(u,v,1)^\top$, express its ray and origin in **camera zero** coordinates.

$$
R=Q_0^\top Q_i,\qquad
t=Q_0^\top(o_i-o_0),\qquad
r=R K_i^{-1}p,\qquad
X_0=t+\lambda r.
$$

The ray is unnormalized. Its parameter $\lambda$ is target-camera axial depth. A plane in the initial camera frame has equation $n^\top X_0=d$. Solving for the intersection gives

$$
\lambda=\frac{d-n^\top t}{n^\top r},
\qquad
p_0\sim K_0\left[(d-n^\top t)I+t n^\top\right]R K_i^{-1}p.
$$

The symbol $\sim$ denotes equality up to homogeneous scale. Divide the first two components by the third before sampling. This is a **target-to-source** map, the direction expected by OpenCV's `WARP_INVERSE_MAP` flag. A valid ray must reach the hypothesized surface in front of the camera. Near the horizon, a renderer needs an explicit rule for rays parallel to or pointing away from that surface.

For a plane parallel to the source image, $n=e_z$ and $\rho=1/d$. Set $a=f_xr_x/r_z$ and $b=f_yr_y/r_z$, using source focal lengths. Expanding the homogeneous division gives the native handheld inner loop.

$$
\begin{aligned}
u_0 &= c_x+a+\rho(f_xt_x-a t_z),\\
v_0 &= c_y+b+\rho(f_yt_y-b t_z).
\end{aligned}
$$

**The source coordinates are affine in inverse source depth.** Compute one rotation-only sample and one displacement vector, then evaluate several depth hypotheses with multiply-adds. At $\rho=0$ only rotation remains. With unchanged orientation, $f_x=50$ pixels, a 5 cm move to the right and a surface 50 cm away, the inverse lookup reads five pixels to the right. The object therefore moves five pixels left in the output. This is a useful check for a reversed pose or translation sign.

## 3. Handheld trajectories

A small pose error can move fine texture by a pixel even when the physical camera is almost still. Both correction paths assume a short initial pause, approximate metric scale and access to the camera path in advance. They use no later images. They can attenuate genuine slow motion and are unsuitable for a strictly causal camera tracker without modification.

### Estimating the first pose

[`calibrate.py`](../benchmark/calibrate.py) takes componentwise medians of poses 1 through 5 as a second estimate of the initial pose. [`real_plus.py`](../benchmark/real_plus.py) instead selects one of those poses by minimum **apparent center displacement at unit depth**. For each candidate, form the relative $R,t$ against the uncorrected start and calculate

$$
F(R,t)=\left\|
\operatorname{diag}(1,16/9)
\left((R e_z)_{xy}+t_{xy}\right)
\right\|_2.
$$

This proxy allows a rotation and lateral translation to cancel. The aspect correction reflects the original 16:9 camera resampled to a square. Both variants blend the initial pose toward their candidate with weight

$$
w=\frac{1}{1+(\delta_R/0.1)^4+(\delta_{xy}/0.05)^4}.
$$

Here $\delta_R$ is the Frobenius norm of the difference between candidate and original orientation divided by $\sqrt{2}$, and $\delta_{xy}$ is the change in their first two world coordinates. Large initial motion reduces the correction. Interpolated rotations are re-orthogonalized by SVD. The refined version explicitly enforces determinant $+1$.

### Suppressing implausible jitter

After rebasing, the refined path shrinks small displacements. Let $A=\lVert R-I\rVert_F/\sqrt{2}$. This is a chordal magnitude, equal to $2\sin(\theta/2)$ for a rotation angle $\theta$. With angular scales converted to radians, the gain is

$$
m=\left(\frac{F}{0.35^\circ}\right)^2+
  \left(\frac{A}{0.05}\right)^2+
  \left(\frac{\lVert t_{xy}\rVert_2}{0.05}\right)^2+
  \left(\frac{t_z}{0.2}\right)^2,\qquad
g=\frac{m}{1+m}.
$$

Scale $t$ by $g$ and project $I+g(R-I)$ back onto the rotation group. For this updated pair, recompute $A$ and replace the axial displacement with

$$
t_z^\star=\frac12\left[
-\frac{t_{xy}^\top (R e_z)_{xy}}{\max(0.3,1+R_{zz})}
+\frac{A^2}{A^2+0.35^2}\,t_z
\right].
$$

The first term is the axial shift of an ideal orbit about a pivot behind the camera. For a pivot at $-L e_z$, the relative translation is $L(R e_z-e_z)$, which gives the stated expression before denominator clipping. A straight dolly move violates this prior. Finally, a symmetric three-sample filter nudges interior poses toward their neighbors, most strongly for very small steps. This last stage uses the next **pose**.

The earlier correction omits the center-flow term and the orbit and temporal filters. It uses scales of 0.5 degrees, 2 cm lateral and 8 cm axial for its small-motion gain, then attenuates the world-z change by up to 75% near rest. That choice depends on the initial world axes being close to the camera axes.

## 4. Handheld rendering and missing pixels

The [Python wrapper](../benchmark/handheld.py) passes corrected float64 paths and intrinsics to [`handheld.cpp`](../benchmark/handheld.cpp). The kernel uses three inverse depths $(0.4,1,1.6)$ with weights $(1,2,1)/4$. The Python reference uses $(0,0.5,1,1.5,2)$ with weights $(1,4,6,4,1)/16$. Both reject planes with $1-\rho t_z\leq0$ and directions behind the source camera. The weighting approximates uncertainty in **where to sample**. It does not determine which surface truly occludes another.

For the native 128-pixel square, define

$$
\begin{aligned}
D^2&=(f_xt_x)^2+(f_yt_y)^2+2731\,t_z^2,\\
\sigma&=\sqrt{D^2/36+4\theta^2},\\
c&=(1+D^2/576+0.64\theta^2)^{-1/2}.
\end{aligned}
$$

The axial coefficient approximates $(128^2+128^2)/12$, the mean squared distance from the center of the image. The native renderer builds a box-filtered image pyramid from 128 down to 8 pixels wide. It moves to successively coarser levels at $\sigma=0.58,1.35,2.65,5.2$. It evaluates the projection every 1, 2 or 4 pixels, with transitions at 1.05 and 3.7, and interpolates between samples.

For each plane, let $a_k$ be its mixture weight multiplied by the soft image-boundary mask. Invalid planes contribute zero. With sampled colors $I_k$ and background estimate $B$, the blend before contrast suppression is

$$
C=c\sum_k a_k I_k+\left(1-c\sum_k a_k\right)B.
$$

Do not renormalize the surviving planes to sum to one. Missing probability mass deliberately goes to the background. The original kernel uses smoothed row colors. The refined version blends a coarse rotation-only projection with a nearby unit-depth estimate, then draws uncertain predictions toward the input mean. The five-plane Python version uses a continuous Gaussian blur and estimates its background from low-variance patches weighted toward the sides of the image. It reduces contrast toward the predicted frame mean. These choices explain why a port that merely changes the number of planes will not reproduce both outputs.

## 5. Synthetic views in a z-up world

[`fastsyn.py`](../benchmark/fastsyn.py) calls [`fastsyn.cpp`](../benchmark/fastsyn.cpp) on the original trajectory. Here the world has a known up axis, so the code can intersect ground rays directly. The inverse depth in this renderer refers to the **target** camera. Substituting it into the handheld formula for inverse source depth would give the wrong mapping under forward translation.

Let $s=K_i^{-1}p$ be the target ray in target axes and $D=-e_z^\top Q_i s$ its downward component in the world. The initial camera height $h$ is the world z coordinate if it lies in $[1.3,2.0]$, otherwise 1.6. For the three hypotheses, choose height factors $\eta=(1,0.9,1.1)$ and backdrop depths $b=(25,50,15)$ in scene units.

$$
\begin{aligned}
h_m &= \max(0.5,\, \eta_m h+o_{i,z}-o_{0,z}),\\
\rho_m &= \max(1/b_m,\,D/h_m),\\
q_m &= K_0\bigl(Rs+\rho_m t\bigr),\qquad
p_{0,m}=\left(q_{m,x}/q_{m,z},\,q_{m,y}/q_{m,z}\right).
\end{aligned}
$$

The larger inverse depth is the nearer intersection. Upward rays take the backdrop. The kernel discards $q_{m,z}<0.01$. A strong lateral shift increases the estimated uncertainty of the lookup, leading to coarser sampling and less trust near image boundaries.

| Condition in priority order | Surfaces and output sampling |
|---|---|
| Positive attached-foreground weight | First hypothesis at every pixel |
| Translation length below 0.35 | First hypothesis at every pixel |
| Translation length below 3 | Three hypotheses weighted 0.5, 0.25, 0.25 at every pixel |
| Longer translation | The same three surfaces on a two-pixel grid with interpolation |

### Why a nearby pivot changes the picture

An over-the-shoulder camera can rotate around a point near a foreground subject. A stationary pivot $P$ in camera-relative coordinates satisfies $(I-R)P=t$. The native code approximates yaw using $a=1-R_{xx}$ and $b=R_{xz}$ and solves the horizontal block.

$$
P_x=\frac{a t_x+b t_z}{a^2+b^2},\qquad
P_z=\frac{a t_z-b t_x}{a^2+b^2}.
$$

The kernel requires $a^2+b^2>10^{-4}$, $|t_y|<0.075$ and $0.12<P_z<0.9$. A distance and lateral-offset taper further reduces the weight. A plausible pivot activates a soft head, neck and shoulder mask. It suppresses the displaced copy and preserves some original foreground color at its old screen position. A second weak cue retains smooth, nearly neutral equipment near the sides. Neither mask identifies or tracks an actual person. A nearby pivot without an attached subject can produce a false stationary patch.

The synthetic renderer mixes colors in a compressed space, $E(v)=(v+10)^{1/4}$ with inverse $E^{-1}(x)=x^4-10$. Its background uses row profiles from harmonic and square-root means, elevation relative to the original view, and a blue-sky cue from the top 16 rows. These heuristics can extend a horizon or a dark wall. They cannot reconstruct hidden objects. The final screen-relative foreground blend happens after decoding the projected scene.

## 6. What changes for EMG-1

The [revised workstation pilot](../benchmark/pilots/emg_v2/README.md) has a different coordinate system, camera and scoring protocol. It uses the first rectified head-left RGB frame and supplied odometry. Its [reader](../benchmark/pilots/emg_v2/mcap_subset.py) composes the camera-link pose with the static optical transform, aligns samples by recorder log time and rescales the rectified projection matrix. There is no MemoBench route switch or handheld startup correction.

The [workstation renderer](../benchmark/pilots/emg_v2/workstation.py) assumes that world **positive y** is down, so its source-frame plane normal is $n=Q_0^\top e_y$. It uses the general plane equation in section 2, with distances below the initial camera. For a normalized pixel center $(x,y)$, the foreground prior is

$$
A(x,y)=\exp\left[-\left(\frac{x-0.5}{0.35}\right)^2
                  -\left(\frac{y-0.78}{0.32}\right)^2\right].
$$

The tabletop distribution places weights $(1,4,6,4,1)/16$ at heights 30, 40, 50, 60 and 70 cm below the initial camera. A second distribution raises each surface by 10 cm. The mixture is $(1-A)$ times the table distribution plus $A$ times the raised one. Above the horizon or when a plane is already behind the target camera, its projection falls back to distant rotation.

At elapsed time $\tau$ in seconds, smoothing grows with time and camera turn. A separate factor $1-\exp(-\tau)$ increases diffusion near the work area and preserves coarse wearer-relative colors at the bottom. The renderer partly compensates exposure by multiplying the prediction by $\sqrt{(\bar I_0+10)/(\bar C+10)}$, where the bars are means over all pixels and channels. This uses predicted brightness alone after the initial observation.

The [pilot results](../benchmark/pilots/emg_v2/results/summary.json) help separate the geometric assumption from the complete method. On the same 30 clips, the original five planes yielded 15.704 dB pooled PSNR and the horizontal table control 15.702 dB. The full revision reached 16.203 dB. Several changes contribute together. The table orientation alone cannot explain the gain. Six clips informed development of this revision and 24 were reserved for it. The full-set pooled gain over static was 3.398 dB, compared with 3.235 dB on the reserve.

## 7. Reproducing and interpreting the measurements

### The first frame and the averaging rule

[MemoBench pixel metrics](../benchmark/metrics.py) compute per-frame MSE over all BGR samples in float32. For error $e$ below $10^{-10}$, the helper returns 99 dB. Otherwise it returns $10\log_{10}(255^2/e)$. Each method returns the exact first image. A clip whose mean over frames 1–80 is $P$ therefore has full-video mean

$$
P_{\mathrm{full}}=\frac{99+80P}{81}.
$$

For $P=18$ dB this adds exactly 1 dB. [`evaluate.py`](../benchmark/evaluate.py) averages frame scores within each clip, rounds each clip result to four decimal places, then averages clip scores. The workstation pilot excludes the input and reports **both** mean frame PSNR and PSNR calculated from pooled MSE. Averaging decibels converts the geometric mean of positive errors, while pooling converts the arithmetic mean. Mixing these conventions can change the apparent ranking.

SSIM uses a single grayscale channel after `COLOR_BGR2GRAY`. Local moments use an 11 × 11 Gaussian window with standard deviation 1.5 pixels. With $C_1=(0.01\cdot255)^2$ and $C_2=(0.03\cdot255)^2$, the score is the spatial mean of

$$
\frac{(2\mu_X\mu_Y+C_1)(2\sigma_{XY}+C_2)}
     {(\mu_X^2+\mu_Y^2+C_1)(\sigma_X^2+\sigma_Y^2+C_2)+10^{-8}}.
$$

### Four checks before comparing a number

1. **Match the grid.** The [display experiment](../benchmark/display.py) enlarges native predictions with bilinear interpolation and independently area-resizes the original targets. The 11-pixel window spans a smaller portion of the enlarged image. On the real split, Sprint SSIM changes from [0.64359 at 128 × 128](../benchmark/scores/summary.csv) to [0.71889 at 640 × 360](../benchmark/scores/display_summary.csv) with no new input information. Even the first enlarged prediction can differ from the independently resized target.
2. **Match the frame mask.** `_without_first` removes only index zero. `_moving` removes every raw pose and intrinsics pair matching the initial pair within $10^{-5}$ per entry. It can retain a stationary camera elsewhere. The native renderer's own shortcut checks the path it receives, which can already be corrected. [Reappearance scoring](../benchmark/revisit.py) resamples reference frames from the annotated return boundary separately and compares them to the corresponding output tail. It is not a slice of the ordinary per-frame scores.
3. **Match the method and the bytes.** Keep numeric clip IDs as strings. Use the pinned [manifest and checksums](../benchmark/download.py), the original decode path and native BGR order. Build the three native libraries with [`build.py`](../benchmark/build.py) before importing `methods`. Clang or GCC vector support is required. Decoder changes and floating-point contraction can change rounded bytes. The [Sprint hashes](../benchmark/scores/sprint_sha256.csv) cover complete contiguous arrays before video encoding.
4. **Match the timing boundary.** [`workers.h`](../benchmark/workers.h) shares one read-only scene across at most six workers, including the caller. It assigns complete output frames to workers. The synthetic serial path can reuse an exactly repeated preceding camera. [The timing harness](../benchmark/timing_pair.py) checks byte parity between one and six workers. Its input is already in memory. Decoding, pose estimation, evaluation and video export have their own costs.

To audit both sets of recorded scores offline, run these commands from the repository root without Python optimization. The [benchmark guide](../benchmark/README.md) covers regeneration from the original files.

```sh
python3 benchmark/verify.py
python3 benchmark/pilots/emg_v2/verify_scores.py
```

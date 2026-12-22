# Dynamics, contact and visual memory

In trial 100425, two fingers touch a 448.2 g cylinder. With the Firm controller the cylinder rises **0.78 mm** and slips. With Precision it rises **148.64 mm** and comes to rest **0.76 mm** from the bowl center. Both controllers use the same 22 N limit per finger. The difference comes from how much of that force the controller can sustain and how much acceleration it asks the object to follow.

The same distinction matters when predicting images. A command describes where the hand should go. Contact determines whether the object goes with it. The [Panda simulator](../studio_engine/engine.py#L174-L255) resolves those contacts. The [camera revisit experiment](../memory_lab/run.py#L73-L161) asks what a predictor can infer when it has only earlier views of the scene.

## From a waypoint to a joint command

The [scene generator](../studio_engine/scene.py) supplies the object geometry and initial pose, destination and camera calibration. The [planner](../studio_engine/planner.py#L48-L98) uses that geometry directly. It approaches from above, descends, closes the jaws, lifts, transfers, lowers, releases, retreats and returns home. The target remains a free rigid body throughout the rollout.

Let $p_h$ and $R_h$ be the hand position and orientation in world coordinates. The tool center lies 102.9 mm along the hand's local $z$ axis. The [inverse kinematics solver](../studio_engine/planner.py#L11-L46) aims the tool downward and uses the skew part of the orientation discrepancy as a local rotation error.

```math
\begin{aligned}
p &= p_h + 0.1029\,R_h e_z \\
R_\star &= \operatorname{diag}(1,-1,-1) \\
D &= R_\star R_h^\top \\
e &= \begin{bmatrix}
p_\star-p \\[2pt]
\operatorname{vee}\!\left((D-D^\top)/2\right)
\end{bmatrix}
\end{aligned}
```

Here $\operatorname{vee}$ extracts entries $(3,2)$, $(1,3)$ and $(2,1)$ of a skew matrix. For the six-row tool Jacobian $J$ restricted to the seven arm joints, the damped least-squares update is

```math
\Delta q = J^\top (J J^\top + 10^{-5} I_6)^{-1} e
```

The solver rescales the update if any joint would move more than 0.18 rad in one iteration, then clips each angle 0.005 rad inside its joint limits. It accepts a maximum absolute error component below $2\times10^{-7}$ and raises an error after 35 unsuccessful iterations. This tolerance applies to the planning model. Servo tracking and object placement have their own errors.

### Timing and acceleration

Between Cartesian waypoints, the planner advances by a fifth-degree polynomial. For a move of duration $T$ and normalized time $s=t/T$,

```math
\begin{aligned}
b(s) &= 10s^3-15s^4+6s^5 \\
p(t) &= p_0 + b(s)(p_1-p_0) \\
b''(s) &= 60s(1-s)(1-2s)
\end{aligned}
```

Velocity and acceleration vanish at both endpoints. For a vertical lift of height $h$, the maximum positive acceleration occurs at $s=(3-\sqrt{3})/6$.

```math
a_{\max}=\frac{10}{\sqrt{3}}\frac{h}{T^2}
```

This is the acceleration of the continuous reference. The implementation rounds each motion and dwell to a whole number of capture intervals, solves IK at those samples, then interpolates the resulting joint targets. At 20 Hz, the Standard lift requested at 0.92 s takes 18 intervals, or 0.90 s.

## Force available at the jaws

The [model builder](../studio_engine/world.py#L167-L228) starts with the [Panda model](../studio_engine/panda/panda.xml), enables gravity compensation on the moving robot links and replaces the coupled gripper tendon with two independent slide servos. The seven arm servos use position and velocity gains with torque limits of 87 N·m on joints 1–4 and 12 N·m on joints 5–7. The object and distractors respond to gravity and contact.

For a finger slide at position $x$ with target $u$, the signed servo effort in newtons is

```math
F_{\rm motor}=\operatorname{clip}\!\left(k_p(u-x)-k_v\dot{x},-22,22\right)
```

Each target is bounded between 0 and 40 mm. The open target is 39 mm per side. For object width $w$ and requested preload distance $\delta$, the closed target is $\max(0,w/2-\delta)$. A stationary finger stopped at the nominal surface therefore requests approximately $\min(22,k_p\min(\delta,w/2))$ newtons. Preload describes the distance between the blocked slide and its command. It does not prescribe penetration into the object.

| Setting at 20 Hz | Standard | Firm | Precision |
|---|---:|---:|---:|
| Position gain, N/m | 850 | 850 | 1,000 |
| Velocity gain, N·s/m | 17 | 17 | 25 |
| Requested preload per side | 9 mm | 24 mm | 24 mm |
| Nominal force per side after clipping | 7.65 N | 20.40 N | 22.00 N |
| Lift / transfer / lower motion, s | 0.90 / 1.35 / 0.95 | 1.50 / 1.70 / 1.50 | 2.60 / 2.60 / 2.60 |
| Nominal release clearance | 3.0 mm | 0.2 mm | 0.2 mm |
| Episode duration / samples | 8.4 s / 169 | 11.2 s / 225 | 14.3 s / 287 |

[Firm and Precision](../control_lab/grip.py) move the jaws over one second using a trapezoidal velocity profile. Each ramp occupies 20% of the interval. For travel $d$, the top speed of the command is $d/(0.8T)$, at most 48.75 mm/s here. The [runtime gains](../studio_engine/world.py#L211-L226) also change under Precision. A comparison with Firm combines a change in timing and a change in servo response.

### Why the cylinder slipped

For two opposing, equally loaded contacts with normal force $N$ per side and sliding friction coefficient $\mu$, the ideal upward friction capacity is $2\mu N$. Supporting mass $m$ while accelerating upward at $a$ requires

```math
N_{\rm required}=\frac{m(g+a)}{2\mu}
```

For [seed 100425](../control_lab/results/stress.csv), $m=0.4482$ kg and $\mu=0.1014$. At rest the estimate is **21.68 N** per finger. The cylinder radius is 25 mm. Even a zero opening target at the original 850 N/m gain requests only 21.25 N at that radius. The requested lift extends from 35 mm to 184 mm above the table, so $h=0.149$ m.

| Controller | Peak reference acceleration | Estimated peak demand per side | Simulated maximum lift |
|---|---:|---:|---:|
| Standard | 1.062 m/s² | 24.03 N | 0.06 mm |
| Firm | 0.382 m/s² | 22.53 N | 0.78 mm |
| Precision | 0.127 m/s² | 21.96 N | 148.64 mm |

Precision leaves about 0.04 N of ideal margin at peak acceleration. The estimate assumes perfectly symmetric contacts and ignores lateral loads, torque, compliance and tracking error. It explains the sensitivity of this case. It cannot certify a grasp. The [paired trial code](../control_lab/precision.py) and [recorded summaries](../control_lab/results/precision/summary.json) compare the controllers on the same configurations.

## Integration, sensing and task success

For a capture rate $f$, the [simulation clock](../studio_engine/world.py#L167-L178) uses $n=\max(1,\operatorname{round}(600/f))$ physics steps per sample and $\Delta t=1/(nf)$. At 20 Hz each 50 ms interval contains 30 steps. For step $k$ between samples $i$ and $i+1$, the [rollout](../studio_engine/engine.py#L174-L254) supplies the command

```math
u_{i,k}=u_i+\frac{k}{n}(u_{i+1}-u_i),\qquad k=1,\ldots,n
```

MuJoCo advances the model with the `implicitfast` integrator and an elliptic contact cone. At each capture point the engine recomputes derived quantities so positions and contact estimates share the same timestamp. The exported `action[i]` holds the next target, with the last row repeated. The full-precision `sim_ctrl[i]` holds the target at the current sample.

### What a tactile cell measures

The [contact sensor](../studio_engine/engine.py#L76-L112) sums the nonnegative normal component of each target–finger contact wrench. It assigns contacts by finger body. A contact outside the nominal pad is clipped to the map edge. For a contact at finger-local coordinates $(x,y,z)$ in metres, its continuous column and row are

```math
\begin{aligned}
u &= \operatorname{clip}\!\left(16(x/0.017+0.5)-0.5,0,15\right) \\
v &= \operatorname{clip}\!\left(16((0.0445-z)/0.018+0.5)-0.5,0,15\right)
\end{aligned}
```

Each normal load $F_c$ spreads over the $16\times16$ grid with a Gaussian kernel of width 0.95 cells. Renormalizing each kernel on the finite grid preserves total force even at an edge.

```math
\begin{aligned}
w_{cij}&=\exp\!\left(-\frac{(j-u_c)^2+(i-v_c)^2}{2(0.95)^2}\right) \\
T_{ij}&=\sum_c F_c\frac{w_{cij}}{\sum_{a,b}w_{cab}} \\
\sum_{i,j}T_{ij}&=\sum_c F_c
\end{aligned}
```

The [pressure export](../studio_engine/engine.py#L275-L309) divides each cell's force by the nominal area $17\times18/256$ mm². Numerically, $P_{ij}=256000\,T_{ij}/306$ kPa. This is a spatial average of simulated normal force. The kernel does not model pad deformation, shear or local material stress.

The motor limit bounds actuator effort. Contact impulses can produce larger normal loads. In the [Firm stress audit](../control_lab/results/summary.json), the largest actuator effort was 21.31 N and the largest one-sided contact load was 32.29 N. Measured slide speed exceeded 50 mm/s in five trials, including a 794.6 mm/s rebound on the failed grasp. The [independent replay](../control_lab/control_cli.py) samples every physics step, so it can detect peaks missed by the 20 Hz episode summary. These rates are a limitation of the simulation for hardware use.

### The seven checks

The [evaluator](../studio_engine/engine.py#L114-L171) requires every check below. At 20 Hz the sustained-grasp window is three consecutive samples and the final window contains five samples. For other capture rates the lengths are $\max(2,\operatorname{round}(0.15f))$ and $\max(2,\operatorname{round}(0.25f))$.

| Check | Requirement |
|---|---|
| Bilateral grasp | At least once, both normal forces exceed 0.2 N. |
| Lifted while grasped | Throughout the sustained window, both forces exceed 0.2 N and the target is more than 60 mm above its initial height. |
| Inside goal | Final horizontal error is below the available radius and vertical support error is below 3 mm. |
| Upright | Final tilt is below 10°. |
| Released | During the final window both forces stay below 0.05 N. The final measured gap exceeds object width by more than 4 mm. |
| Supported | At every final-window sample, a target–goal contact has normal force above 0.0001 N. |
| Settled | Final translational speed is below 15 mm/s and every final-window position is within 2 mm of the last position. |

For a destination with horizontal dimensions $W,D$ and wall thickness $b$, the available radius is $\min(W,D)/2-b-r$. The conservative footprint radius $r$ is 54 mm for the mug including its handle, 25 mm for the cylinder and $24\sqrt2$ mm for the block. The desired center height is half the object height plus the support height. With the exported quaternion ordered $(x,y,z,w)$, tilt is $\arccos(\operatorname{clip}(1-2(x^2+y^2),-1,1))$.

### Paired controller results

The [trial generator](../trials.py) varies object, goal, transfer direction, distractors, mass and fingertip friction. Standard loads span 40–140 g with friction coefficients from 0.8 to 1.8. Stress loads span 180–450 g with coefficients from 0.1 to 0.65. The controllers share the same configuration on each row. Each cell below gives successful placements out of 1,000 followed by the median horizontal error in millimetres **across all attempts**.

| Suite and seed range | Standard | Firm | Precision |
|---|---:|---:|---:|
| [Standard 100001–101000](../control_lab/results/precision/standard.csv) | 1,000 / 0.733 | 1,000 / 0.510 | 1,000 / 0.290 |
| [Stress 100001–101000](../control_lab/results/precision/stress.csv) | 789 / 0.626 | 999 / 0.330 | 1,000 / 0.589 |
| [Stress 200001–201000](../control_lab/results/precision/stress2.csv) | 775 / 0.625 | 998 / 0.334 | 1,000 / 0.574 |
| [Fresh stress 300001–301000](../control_lab/results/precision/fresh.csv) | 793 / 0.625 | 998 / 0.334 | 1,000 / 0.550 |

The first two stress blocks informed Precision development. On the fresh block, Precision recovered the two Firm misses at a cost of 3.1 additional seconds per episode. Firm still finished closer to the goal center at the median. A controller can make more successful placements while losing some typical positioning accuracy. These tests cover the listed simulation ranges and scripted pickup geometry.

## What a replay can establish

[Forward replay](../studio_engine/predict.py#L28-L93) uses the full initial generalized position and velocity, scene parameters, known dynamics and the command sequence. It does not read later observed states during prediction. Holding both jaw targets at 39 mm preserves the arm commands and gives an alternative trajectory.

The [comparison](../studio_engine/predict.py#L95-L163) excludes frame zero. For $L$ future frames it reports object-center RMSE in metres,

```math
E_{\rm pose}=\sqrt{\frac{1}{L}\sum_{t=1}^{L}\|\hat p_t-p_t\|_2^2}
```

The three coordinate errors contribute to one squared distance per frame. RGB and depth errors instead average over individual scalar samples. Identical RGB is recorded as `rgb_exact=true` with a null PSNR. Exact replay checks numerical consistency under the same physics. Comparing changed commands to the factual run measures divergence. A single factual recording provides no ground truth for the alternative action.

## Reconstructing a view from memory

The [camera experiment](../memory_lab/apparatus.py#L13-L106) uses 24 seeded scenes and two turns per scene, 25° and 45°. Each 320 × 240 source image has calibrated RGB and optical-axis depth. The final off-axis image contains no visible target object in any of the 48 views. Three older views look toward the table from different positions. None uses the requested camera pose.

For pixel $\tilde p=(u,v,1)^\top$ at depth $d$, let $(R_s,t_s)$ and $(R_q,t_q)$ map source and query coordinates into the world. The [reprojection code](../memory_lab/reprojection.py#L28-L44) uses integer pixel centers, with camera axes pointing right, down and forward.

```math
\begin{aligned}
X &= R_s(dK_s^{-1}\tilde p)+t_s \\
Y &= R_q^\top(X-t_q) \\
\hat p &= \frac{(K_qY)_{1:2}}{Y_z}
\end{aligned}
```

Only positive source and query depths contribute. Each projected sample votes for up to four neighboring pixels with bilinear weights above 0.02. At each destination pixel, the [depth test](../memory_lab/reprojection.py#L68-L121) retains samples satisfying

```math
z \le z_{\min}+\max(0.003,0.008z_{\min})
```

The renderer averages surviving colors by weight. It fills holes with a coarse-to-fine pyramid that averages valid children and bilinearly upsamples missing values. Coverage counts pixels touched **before** filling. A separate [visibility test](../memory_lab/run.py#L26-L45) backprojects query depth into the source and checks agreement within the larger of 5 mm or 1% of depth. Only scoring uses the query depth and target masks.

### The background can hide a wrong object

The [paired experiment](../memory_lab/run.py#L73-L161) renders predictions before either target. It scores the same predictions once with the original scene and once after a successful pick and place. Each column below pools 48 comparisons over the same 24 scenes.

| Source views | Static PSNR | After action PSNR | After action object-region MSE |
|---|---:|---:|---:|
| Latest off-axis view | 17.83 dB | 17.77 dB | 5,460 |
| Four recent off-axis views | 17.82 dB | 17.76 dB | 5,429 |
| One earlier tabletop view | 28.91 dB | 23.92 dB | 11,158 |
| Three earlier views plus latest | 30.37 dB | 24.23 dB | 11,500 |

In the [recorded results](../memory_lab/results/summary.json), four-view memory reduces post-action whole-image MSE by a factor of 4.43 relative to the latest view. Yet its error over the union of the old and new object silhouettes more than doubles. The stored views reconstruct the kitchen well and still place the object at its former location.

For a region $S_j$ in comparison $j$, [pooled error](../memory_lab/run.py#L163-L200) weights each eligible pixel equally. RGB values lie in the range 0–255.

```math
\begin{aligned}
E_S &= \frac{\sum_j\sum_{p\in S_j}\|\hat I_j(p)-I_j(p)\|_2^2}
{3\sum_j |S_j|} \\
\operatorname{PSNR}_S &=10\log_{10}\left(\frac{255^2}{E_S}\right)
\end{aligned}
```

The table uses full-image pooled PSNR and masked MSE. Taking a mean of per-image decibels gives a different statistic because the logarithm is nonlinear.

### Updating the stored points after an action

The [transport rule](../memory_lab/transport.py) takes the first and last commanded tool positions $p_a,p_b$ for which both jaw targets are below 30 mm. It selects source points within 62 mm horizontally of $p_a$ and between 1.5 and 105 mm above the table. It translates them by

```math
\Delta X =
\begin{bmatrix}
p_{b,x}-p_{a,x} \\
p_{b,y}-p_{a,y} \\
\max(0,p_{b,z}-p_{a,z}-0.003)
\end{bmatrix}
```

The 3 mm allowance matches the Standard release clearance used by this experiment. The rule assumes a single translation. It cannot describe rotation, distinguish nearby objects inside the selection cylinder or reconstruct newly exposed surfaces.

The [feedback variant](../memory_lab/action_test.py#L19-L87) receives the recorded finger loads after the action. During closed-jaw samples more than 75 mm above the initial grasp height, at least 75% must have both forces above 0.5 N. Without those samples or sufficient contact, the stored points stay in place. This is a retrospective update using additional sensor data.

| Recorded condition | Placements | Memory MSE | Command update MSE | Feedback update MSE |
|---|---:|---:|---:|---:|
| Standard | 24/24 | 11,500.3 | 938.2 | 938.2 |
| Slippery, 420 g and $\mu=0.15$ | 0/24 | 84.2 | 4,512.1 | 84.2 |

All errors in this [action study](../memory_lab/action/summary.json) use the union of the old and new object silhouettes. Commands reduced that error by a factor of 12.26 when every transfer succeeded. When every grasp failed, blindly translating the stored object made the prediction worse. Contact history preserved the original view in those failures. The study leaves mixed outcomes, partial slips and mid-transfer drops unresolved.

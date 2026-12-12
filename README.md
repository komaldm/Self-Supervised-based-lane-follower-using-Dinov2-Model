<h1 align="center">🏎️ TurtleBot3 AutoRace</h1>

<h2 align="center">Part II — Self-Supervised Lane Following with DINOv2</h2>

<h3 align="center">Frozen Vision Backbone • Label-Free Training • Adaptive Motion Control</h3>

<p align="center">
  <img src="https://img.shields.io/badge/ROS2-HUMBLE-22314E?style=for-the-badge&logo=ros&logoColor=white" alt="ROS2 Humble">
  <img src="https://img.shields.io/badge/UBUNTU-22.04-E95420?style=for-the-badge&logo=ubuntu&logoColor=white" alt="Ubuntu 22.04">
  <img src="https://img.shields.io/badge/PYTHON-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PYTORCH-2.7-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.7">
  <img src="https://img.shields.io/badge/BACKBONE-DINOV2--SMALL-6A5ACD?style=for-the-badge" alt="DINOv2-small backbone">
  <img src="https://img.shields.io/badge/ROBOT-TURTLEBOT3_BURGER-00AEEF?style=for-the-badge" alt="TurtleBot3 Burger">
</p>

<p align="center"><b>
A self-supervised lane-following system developed and deployed on a physical TurtleBot3 Burger using ROS2 Humble. It replaces the colour-threshold detector of Part I with a frozen DINOv2-small backbone that stays reliable under changing lighting.
</b></p>

<p align="center">
  <a href="#-project-overview">Overview</a> •
  <a href="#how-it-works">How it works</a> •
  <a href="#results">Results</a> •
  <a href="#analysis-what-dinov2-contributes-and-where-it-falls-short">Analysis</a> •
  <a href="#installation">Installation</a> •
  <a href="#running-on-the-robot">Run</a> •
  <a href="#training-your-own-head">Training</a> •
  <a href="#limitations">Limitations</a> •
  <a href="#future-work">Future work</a>
</p>

> **Part I** (classical colour-threshold lane follower): [komaldm/Ros2-AutoRace-Lane-Follower](https://github.com/komaldm/Ros2-AutoRace-Lane-Follower)

---

## 📌 Project Overview

The robot has to follow a lane made of a **yellow** line on one side and a **white** line on the other. Colour thresholding breaks when the light changes, so this project uses DINOv2 patch features, which are largely insensitive to lighting, to find the lines instead.

Key ideas:

- **No hand labels for training.** DINOv2 features are clustered with k-means to find where the lane lines are. Colour rules inside that region produce pseudo-masks that train a small segmentation head. A small hand-labelled set is used only to score the results.
- **Frozen backbone, light head.** DINOv2-small is never fine-tuned. Only a small convolutional head (three classes: background, yellow, white) is trained on top of its patch features.
- **Cluster gate.** At inference, predictions are kept only on patches that the k-means model assigns to the line cluster (cluster 4). This suppresses false detections on the floor and background.
- **Same ROS interface as Part 1.** The node publishes `/detect/lane` on the original 0–1000 scale, so the original AutoRace controller can consume it directly. A stricter adaptive controller is included as well.
- **Safe by default.** Perception never publishes motion commands. The controller starts in preview mode and only drives the motors when `dry_run:=false` is passed explicitly.

### At a glance

| Aspect | Result | Basis |
|---|---|---|
| Hand labels used for training | 0 | Pseudo-masks from DINOv2 clusters and colour rules |
| Trainable parameters | 345,219 (head only) | Computed from the head architecture |
| Frozen backbone parameters | 22,056,576 | DINOv2-small checkpoint |
| Lap time on the AutoRace track | 38.9 s mean over 3 laps (37 to 40 s per lap) | Team-timed, not logged |
| Off-track events | None observed in the timed runs | Team observation, not logged |
| Segmentation F1, full pipeline (yellow / white) | 0.84 / 0.88 | 26 hand-labelled frames, 2.5 % tolerance |
| Lane-centre error against hand-labelled centre | 5.3 px mean, 0.7 % of image width | 25 of 26 labelled frames |
| Valid lane in the logged run | 89.2 % of frames | One normal-light recording |
| Detector throughput, FP32 | 4.08 FPS (CPU), 28.00 FPS (RTX A4000) | Offline benchmark on 12 inputs |

The numbers behind each row, and their limits, are in [Results](#results) and [Analysis](#analysis-what-dinov2-contributes-and-where-it-falls-short).

---

## How it works

```
camera ──► rectified image ──► crop top 40%, resize to 560 px wide
                                         │
                              frozen DINOv2-small (384-d patch features, 14×14 patches)
                                         │
              ┌──────────────────────────┴─────────────────────────┐
        conv head (3 classes)                              k-means cluster gate
        background / yellow / white                        (keep cluster 4 only)
              └──────────────────────────┬─────────────────────────┘
                                         │
                  patch-mask cleanup  +  white-line refinement
                                         │
               bilinear reconstruction to native-resolution masks
                                         │
        lane geometry: boundary fits ► centre line ► lookahead error
                                         │
              /detect/lane  and  /dinov3/lane_geometry
                                         │
                         adaptive controller ► /cmd_vel
```

### 1. Feature extraction

`dinov2_model/lane_common.py` drops the top 40 % of the frame, resizes the crop to 560 px wide (height rounded to a multiple of 14), converts to ImageNet-normalised RGB and runs the frozen `facebook/dinov2-small` backbone (12 blocks, patch size 14, 384 features). The output is one feature vector per 14×14 patch. The backbone weights are verified against SHA256 hashes at load time. Inference runs on CPU or CUDA (FP32, optional FP16 autocast, optional CUDA-graph replay).

### 2. Segmentation head and cluster gate

`dinov2_model/head_model.py` defines the head: a 1×1 convolution (384→128), a 3×3 block, a dilated 3×3 block (dilation 2, so lines stay connected) and a 1×1 convolution to three classes. Each convolution block uses BatchNorm and ReLU.

`dinov2_model/lane_detector.py` then L2-normalises the patch features and assigns each patch to its nearest k-means centre (k = 8, centres in `models/dino/kmeans.npz`). Predictions outside cluster 4 are set to background.

![Effect of the cluster gate](docs/images/cluster_gate_ablation.png)

*One dark-scene frame, raw head output with no clean-up: first without a gate, then with each of the 8 k-means clusters used as the gate. Gate 4 keeps the lane lines almost completely, gate 2 keeps part of them, and the other clusters keep little or nothing. Produced with `research/experiment2/src/check_gate.py`.*

### 3. Mask clean-up

- Connected blobs take their majority colour if at least 65 % pure; patch gaps are closed and blobs smaller than 3 patches are removed.
- White-line refinement keeps white patches only where the white probability is ≥ 0.55, leads the other classes by ≥ 0.10 and lies inside the gate.
- `mask_reconstruction.py` interpolates class probabilities (not labels) to the native image size, so masks are smooth rather than 14 px blocks. A connectivity-preserving step repairs splits caused by interpolation without adding detections the patch mask did not support.

### 4. Lane geometry

`lane_geometry.py` works on the lower 45 % of the image (`roi_y_start: 0.55`):

- Each boundary is reduced to row-wise medians and fitted with robust local quadratics, so tight bends are followed.
- Short gaps (up to 24 rows at 480 px height) are interpolated only when both sides are well supported. Long gaps are rejected.
- **Both lines seen:** the centre is the midpoint, after a left/right ordering check.
- **One line seen:** the centre is offset by 280 units from the visible line. `lane_width_memory.py` can reuse a recently measured lane width for up to 1 s, fading back to the fixed offset by 2 s. Only the width is remembered, never an old centre.
- The centre at the lookahead row (80 % of image height) is published on a 0–1000 scale, where 500 is the image centre.
- `yellow_side` (`left` or `right`) selects the track direction.

### 5. Freshness and safety checks

The node processes only the newest frame, rejects out-of-order or stale source timestamps (`maximum_source_age: 2.0` s), and suppresses lane output if another publisher exists on `/detect/lane`. Invalid frames publish an explicit invalid observation rather than a stale centre.

---

## Results

The results below are **qualitative examples, segmentation scores on 26 hand-labelled frames (head only and full pipeline), team-timed laps and one fully logged hardware run**. The dim- and bright-light driving runs are not yet quantified (see [Limitations](#limitations)).

### Live lane tracking

![Camera, segmentation and lane tracking panels](docs/images/lane_tracking_example.jpg)

*Three-panel view from `presentation.launch.py` (normal lighting): camera, segmentation (yellow and white boundary) and lane tracking. The green curve is the estimated lane centre, the dashed line is the image-centre target, and the HUD shows the signed image error, the commanded speed and the valid-lane rate. In this frame the error is +9 px, the command 0.20 m/s and the lane rate 16.4 FPS.*

### One recorded run (normal lighting)

A 60 s run recorded with `scripts/record.sh`. The recorder is read-only and sends no motion commands. Lighting is an operator label, not measured. No lap markers were set, so lap time, completion and border contacts were not recorded.

| Metric | Value |
|---|---|
| Duration | 60.0 s |
| Camera rate at the model input | 25.6 FPS |
| Frames processed | 17.0 FPS |
| Valid lane estimates published | 15.2 FPS |
| Median neural compute rate | 22.1 FPS |
| Frames with a valid lane | 89.2 % (913 of 1023) |
| Valid frames by state: both lines / yellow only / white only | 574 / 196 / 143 |
| Lookahead centre error: mean absolute | 67.7 px (8.5 % of the 800 px image width) |
| Lookahead centre error: RMS / maximum | 80.0 px / 200.6 px |
| Lookahead centre error: mean signed | +25.5 px |
| Mean commanded speed | 0.154 m/s |
| Mean measured speed (wheel odometry) | 0.149 m/s |
| Time spent moving | 52.9 s |
| Image-to-command latency, median / 95th percentile | 348 ms / 507 ms |

The camera stream is 800 × 600 px. All errors are in image pixels at the lookahead row (80 % of the image height), not physical distances. Latency is the age of the source image when the command is published, and includes camera and PC clock differences; it is not motor response time.

![Centre error, speed and latency over the run](docs/images/run_normal_lighting_performance.png)

*Top: signed lookahead error, with shading for yellow-only (amber), white-only (blue) and lane-lost (grey) intervals. Middle: commanded and wheel-odometry speed. Bottom: image-to-command latency. For about the first 7.5 s almost no valid lane was found (6 of 114 frames) and the commanded speed stayed near zero. The odometry spike above 1 m/s in the first second is a start-up artefact of the wheel odometry: the controller never commands more than 0.22 m/s.*

### Training data and pseudo-labels

![Label-free patch masks across sessions](docs/images/pseudo_label_overview.png)

*First frame of each recording session next to its label-free patch mask (yellow and white), made by `dino_lines.py` from the DINOv2 line cluster. Sessions cover lights on and off, both driving directions and several recording setups. The masks are noisy in places. Pseudo-masks of this kind (or the colour-refined teacher masks built on the same cluster) are the training targets, which is why training uses the augmentation and consistency loss described in [Training your own head](#training-your-own-head).*

![Hand-labelled evaluation frames](docs/images/hand_labelled_eval_frames.jpg)

*Hand-labelled evaluation frames from the same sessions (yellow: yellow line, magenta: white line), made with `label_eval.py`. They are used only for scoring, never for training. The scores are below.*

### Segmentation accuracy on hand-labelled frames

The deployed teacher head (`models/head_teacher`) was scored on 26 hand-labelled frames, two from each of 13 sessions (lights on and off, both driving directions). The scores come from `train_head_gate.py predict` followed by `eval_masks.py`, with the 2.5 % image-width tolerance described in [Training your own head](#training-your-own-head). The predictions are patch masks from the head alone, with and without the cluster gate. They do not include the clean-up, white-line refinement and bilinear reconstruction of the deployed node, so the deployed pipeline may score differently.

| Setting | Colour | Precision | Recall | F1 | Swapped |
|---|---|---|---|---|---|
| Head with cluster gate 4 (deployed) | yellow | 0.94 | 0.75 | 0.84 | 0.11 |
| Head with cluster gate 4 (deployed) | white | 0.88 | 0.87 | 0.88 | 0.00 |
| Head without gate | yellow | 0.91 | 0.79 | 0.84 | 0.19 |
| Head without gate | white | 0.64 | 0.99 | 0.78 | 0.00 |

*Swapped* is the share of true pixels of that colour that the prediction labels as the other colour.

What the numbers show:

- **The gate mainly helps the white line.** It raises white precision from 0.64 to 0.88 and F1 from 0.78 to 0.88, at the cost of some white recall (0.99 to 0.87). Yellow F1 stays at 0.84, but yellow swaps fall from 0.19 to 0.11.
- **Yellow is missed more often than white.** Yellow recall is 0.75. The weakest sessions are `circle_lights_on` (yellow F1 0.72), `circle_ground_lights_on` (yellow 0.75, white 0.74) and `bag_lights_on_2` (yellow 0.78, with 28 % of yellow pixels swapped to white).
- **Lights on and lights off score similarly.** The mean per-session F1 with the gate is 0.82 (lights on, 7 sessions) and 0.85 (lights off, 6 sessions) for yellow, and 0.87 for both for white. With two frames per session, differences this small are within noise.

The scores are tolerant precision, recall and F1, not IoU, and the test set is small, so treat them as indicative. Per-session results are in the CSV files written by `eval_masks.py --csv`.

### Full-pipeline evaluation

The head-only scores leave out the clean-up, white-line refinement, bilinear reconstruction and lane geometry of the deployed node. `research/experiment2/src/eval_pipeline.py` scores those too. It runs the same `LaneDetector` as the ROS node (deployed teacher head, gate 4) on the same 26 hand-labelled frames and measures three things: mask quality inside the controller's region of interest (the lower 45 % of the image), the lane-centre error against a centre derived from the hand labels with the same geometry code, and agreement of the lane state.

| Metric | Definition |
|---|---|
| Tolerant precision / recall / F1 | A pixel counts as correct if a pixel of the same colour in the other mask lies within 2.5 % of the image width. Suits thin lines labelled by clicking. |
| Strict IoU | Overlap divided by union of the two masks. On thin strokes it mostly reflects band width, so it reads low even for a well-placed line. |
| Dilated IoU | The same IoU after widening both masks by the tolerance. The fairer of the two IoU values. |
| Swapped | Share of true pixels of one colour that the prediction labels as the other colour. |
| Lane-centre error | Predicted minus label-derived centre at the lookahead row, in image pixels. This is the quantity the controller consumes. |
| Lane-state agreement | Whether prediction and labels agree on both lines, yellow only, white only or none. |

**Mask quality** (all 26 frames pooled):

| Colour | Precision | Recall | F1 | Strict IoU | Dilated IoU | Swapped |
|---|---|---|---|---|---|---|
| Yellow | 0.96 | 0.75 | 0.84 | 0.29 | 0.54 | 0.04 |
| White | 0.96 | 0.81 | 0.88 | 0.30 | 0.58 | 0.00 |

**Head only versus full pipeline** (same frames, same tolerance; the full pipeline is scored inside the controller's ROI, the lower 45 % of the image, and the head-only run over the lower 60 % kept by the training crop, so the comparison is close but not exact):

| | Head + gate only | Full pipeline |
|---|---|---|
| Yellow precision / recall / F1 | 0.94 / 0.75 / 0.84 | 0.96 / 0.75 / 0.84 |
| Yellow swapped with white | 0.11 | 0.04 |
| White precision / recall / F1 | 0.88 / 0.87 / 0.88 | 0.96 / 0.81 / 0.88 |
| White swapped with yellow | 0.00 | 0.00 |

The clean-up stages trade a little white recall for much higher white precision and cut yellow/white confusion by more than half, with unchanged F1.

**Lane-centre error and lane state:**

| Measure | Value |
|---|---|
| Frames with a centre in both prediction and labels | 25 of 26 |
| Mean absolute centre error | 5.3 px (0.7 % of image width) |
| Median / 95th percentile / maximum | 3.3 px / 17.4 px / 24.3 px |
| Lane state agrees with the labels | 23 of 26 frames (88.5 %) |

| Label state | Predicted state | Frames |
|---|---|---|
| Both lines | Both lines | 22 |
| Yellow only | Yellow only | 1 |
| Yellow only | Both lines | 1 |
| Yellow only | None | 1 |
| Both lines | Yellow only | 1 |

The reference centre comes from the hand labels run through the same geometry code. The error therefore shows how far mask differences move the centre. It is not an independent measurement of the true lane centre. It also differs from the driving error in the recorded run (67.7 px), which measures where the robot's lookahead point sat relative to the image centre while driving.

**By lighting and direction** (mean of per-session F1, full pipeline; two frames per session, so differences of a few hundredths are within noise):

| Group | Sessions | Yellow F1 | White F1 | Yellow recall | White recall |
|---|---|---|---|---|---|
| Lights on | 7 | 0.83 | 0.86 | 0.74 | 0.79 |
| Lights off | 6 | 0.85 | 0.89 | 0.76 | 0.85 |
| Normal direction | 7 | 0.82 | 0.88 | 0.73 | 0.84 |
| Inverse direction | 6 | 0.86 | 0.86 | 0.76 | 0.79 |

The weakest sessions are `circle_lights_on` (yellow F1 0.73), `circle_ground_lights_on` (white F1 0.74, recall 0.59) and `circle_lights_on_inverse` (white F1 0.76, recall 0.61). The highest yellow/white confusion is in `bag_lights_on_2` (0.20 of yellow pixels) and `circle_ground_lights_off_inverse` (0.15).

<details>
<summary>Per-session results (precision / recall / F1)</summary>

| Session | Yellow P | Yellow R | Yellow F1 | White P | White R | White F1 |
|---|---|---|---|---|---|---|
| bag_lights_off | 0.94 | 0.72 | 0.81 | 1.00 | 0.86 | 0.92 |
| bag_lights_on | 0.96 | 0.66 | 0.78 | 0.88 | 0.98 | 0.93 |
| bag_lights_on_2 | 0.93 | 0.74 | 0.82 | 0.98 | 0.97 | 0.98 |
| circle_ground_lights_off | 1.00 | 0.84 | 0.91 | 0.87 | 0.87 | 0.87 |
| circle_ground_lights_off_inverse | 1.00 | 0.75 | 0.85 | 0.90 | 0.99 | 0.95 |
| circle_ground_lights_on | 0.99 | 0.75 | 0.86 | 1.00 | 0.59 | 0.74 |
| circle_ground_lights_on_inverse | 1.00 | 0.89 | 0.94 | 0.99 | 1.00 | 0.99 |
| circle_lights_off | 0.89 | 0.79 | 0.84 | 0.98 | 0.90 | 0.94 |
| circle_lights_off_inverse | 0.97 | 0.73 | 0.84 | 0.99 | 0.71 | 0.82 |
| circle_lights_on | 0.85 | 0.63 | 0.73 | 1.00 | 0.68 | 0.81 |
| circle_lights_on_inverse | 0.99 | 0.70 | 0.82 | 1.00 | 0.61 | 0.76 |
| lights_off_inverse | 0.99 | 0.71 | 0.83 | 1.00 | 0.74 | 0.85 |
| lights_on_inverse | 0.94 | 0.81 | 0.87 | 0.99 | 0.67 | 0.80 |

Session names have the `tb3_autorace_` prefix removed.

</details>

### Driving performance

| Measure | Value | Basis |
|---|---|---|
| Mean lap time | 38.9 s over 3 laps | Team-timed |
| Lap times | 37 s to 40 s per lap (a 3 s range, 7.7 % of the mean) | Team-timed |
| Off-track events | None observed in any timed run | Team observation, not logged |
| Controller speed limit | 0.22 m/s, the TurtleBot3 Burger's maximum linear speed | `adaptive_lane.py` defaults |
| Mean commanded / measured speed | 0.154 / 0.149 m/s | Logged normal-light run, includes about 7.5 s of start-up at near-zero speed |
| Valid lane estimates | 89.2 % of frames | Logged normal-light run |

Lap times and the absence of off-track events come from the team's own timing and observation. No lap markers were set in the logged run, so these two lines are not backed by a recording.

How to read these numbers:

| Question | Answer from the data |
|---|---|
| Does 38.9 s show a fast perception system? | Not by itself. The robot averaged 0.149 m/s, about 68 % of its 0.22 m/s limit, and the limit is a property of the robot. If the logged run is representative, running at the limit throughout would shorten a lap by at most about a third. Lap time here mostly reflects the speed policy. |
| What do the lap times show? | Repeatability: three laps within 37 to 40 s, with no departure from the track. That points to stable perception and steering at this speed. Three laps is a small sample. |
| Is it faster than another method? | Unknown. No lap time from the Part 1 detector or another model on the same track is recorded here, so no claim of faster or slower is made. |
| What is the more informative number? | Reliability (laps completed without leaving the track) and perception accuracy (F1 and centre error above), which do not depend on the speed cap. |

---

## Analysis: what DINOv2 contributes, and where it falls short

### What DINOv2 contributes

| Contribution | How it shows up in this project | Evidence |
|---|---|---|
| No hand labels for training | k-means on patch features finds the line cluster; colour rules inside it make pseudo-masks; hand labels only score the result | Training pipeline; 26 labelled frames used for scoring only |
| Small trainable part | The head has 345,219 trainable parameters, 1.6 % of the 22,056,576 frozen backbone parameters | Head counted from `head_model.py` with the checkpoint's hidden width of 128; backbone counted from the safetensors header |
| Semantic gate that removes false lines | Without the gate, white precision is 0.64. With it, 0.88. Yellow swaps fall from 0.19 to 0.11 | Head-only ablation on 26 frames |
| High precision | 0.96 for both colours in the full pipeline, so few false lines pull the centre off | Full-pipeline evaluation |
| Similar accuracy with lights on and off | Yellow F1 0.83 on, 0.85 off; white 0.86 on, 0.89 off | Per-session means, 7 and 6 sessions |
| Works in both driving directions | Yellow F1 0.82 (normal) and 0.86 (inverse); white 0.88 and 0.86. One launch argument (`yellow_side`) switches direction | Per-session means; no retraining |
| Accurate lane centre | 5.3 px mean error against the label-derived centre | 25 frames |
| Identical results on CPU and GPU | Same masks, states and centres on 12 archived inputs | Offline benchmark in `src/dinov2_model/README.md` |

### Design comparison with a supervised U-Net

No U-Net was trained or evaluated in this project. The table below compares design properties of this pipeline with those of a compact, end-to-end supervised U-Net of about 6 M parameters, a common choice for lane segmentation. The last column states which design is expected to have the advantage; it is a design argument, not a measured result. The head-to-head experiment is listed under [Future work](#future-work).

| Aspect | This pipeline (frozen DINOv2-small + head) | Compact supervised U-Net (about 6 M parameters) | Expected advantage |
|---|---|---|---|
| Training labels | None. Pseudo-masks from clusters and colour rules | Per-pixel masks, drawn by hand or generated | DINOv2 |
| Parameters trained | 0.35 M (head only) | About 6 M (all weights) | DINOv2 |
| Parameters used at inference | 22.4 M (22.06 M backbone + 0.35 M head) | About 6 M | U-Net, about 3.7 times smaller |
| Output resolution | One decision per 14 × 14 px patch, then bilinear reconstruction | One decision per pixel | U-Net |
| Thin-line boundaries | Limited by the patch grid. Yellow recall 0.75 | Typically sharper when trained on pixel labels | U-Net |
| Detector speed | 4.08 FPS on CPU, 28.00 FPS on an RTX A4000 (offline, 12 inputs) | Typically faster on CPU because of its size; not measured here | U-Net |
| Image-to-command latency | Median 348 ms, 95th percentile 507 ms in the logged run (includes camera and clock offsets) | Not measured | U-Net, if its network is faster |
| Lighting robustness | Pretrained features plus photometric augmentation; F1 similar with lights on and off | Depends on how much lighting variety its labelled data covers | DINOv2 (expected) |
| Quality ceiling | Pseudo-label quality | Label quality | Depends on the labels |
| Adapting to a new track | Pick the gate cluster by inspection, retrain a small head | Label new frames, retrain the whole network | DINOv2 for labelling effort; neither is automatic |
| Inspecting failures | The cluster gate and patch masks can be viewed separately | Single output map | DINOv2 |

### Where DINOv2 is not the better choice

| Weakness | Evidence | Consequence |
|---|---|---|
| Coarse patch grid | Yellow recall 0.75 in both evaluations; masks come from 14 px patches | About a quarter of the yellow line pixels are missed, most likely thin or distant segments (not analysed separately). The geometry code interpolates short gaps (up to 24 rows) |
| Heavy for a small robot | 4.08 FPS on CPU against 28.00 FPS on a GPU; 22.4 M parameters | Real-time use needs a GPU or a smaller student model |
| Latency | Median 348 ms, 95th percentile 507 ms from image to command in the logged run | Steering reacts to an older view of the track. The controller uses preview steering and age limits to cope, and latency probably limits safe speed (not tested) |
| Pseudo-labels cap accuracy | The head learns noisy targets (see the pseudo-label overview) | Errors in the teacher masks carry into the head |
| Manual gate choice | Cluster 4 was found by looking at cluster previews | A new camera or track needs this step repeated by hand |
| Yellow/white confusion remains | 4 % of yellow pixels overall, 20 % in `bag_lights_on_2` | The geometry assigns boundaries by colour, so a swapped colour puts pixels on the wrong boundary |
| Frozen features | The backbone is never adapted to this track; only the head learns from it | Details that the generic features do not encode cannot be recovered by the head |
| Narrow validation | One track, one robot, 26 labelled frames, closed-loop metrics for normal light only | Results may not carry over to other settings |

---

## Repository structure

```
.
├── DINO_WORKSPACE.txt              Detailed workspace notes and commands
├── config/
│   ├── runtime.env                 DINO_PYTHON default (override with env var)
│   └── robot_camera_20fps.yaml     Reference camera_ros settings for the robot
├── scripts/                        Convenience wrappers (see "Running on the robot")
├── manifests/source_files.json     Source file manifest
├── src/
│   ├── dinov2_model/               ROS 2 perception package
│   │   ├── dinov2_model/           Detector, geometry, ROS node, presentation viewer
│   │   ├── config/                 dinov2_model.yaml, baseline.yaml, patch_masks.yaml, …
│   │   ├── launch/                 dinov2_model.launch.py, presentation.launch.py
│   │   ├── models/                 DINOv2-small, teacher head, baseline head, k-means centres
│   │   ├── tools/                  Offline check, benchmarking, latency, recording
│   │   ├── docs/live_evaluation.txt
│   │   └── test/                   Unit tests and small fixtures
│   └── turtlebot3_autorace/
│       ├── turtlebot3_autorace_mission/   Adaptive and original lane controllers
│       └── turtlebot3_autorace_camera/    Camera calibration and rectification
└── research/experiment2/src/       Self-supervised training pipeline
```

The two helper packages come from the ROBOTIS [turtlebot3_autorace](https://github.com/ROBOTIS-GIT/turtlebot3_autorace) project, with the adaptive controller added on top.

---

## Requirements

| Component | Version / note |
|---|---|
| OS | Ubuntu 22.04 |
| ROS | ROS 2 Humble (system install; provides NumPy and OpenCV) |
| Python | 3.10 (system Python of Ubuntu 22.04) |
| PyTorch | 2.7.0 (CPU, or `2.7.0+cu128` for CUDA) |
| Transformers | 4.57.1 |
| Pillow | 10.4.0 |
| Robot | TurtleBot3 Burger with a front camera |

The controller's software limits assume the Burger: speed is capped at 0.22 m/s and wheel separation is 0.160 m.

---

## Installation

```bash
git clone https://github.com/komaldm/Self-Supervised-based-lane-follower-using-Dinov2-Model.git
cd Self-Supervised-based-lane-follower-using-Dinov2-Model
```

**1. Python environment.** It must see the system ROS, OpenCV and NumPy packages:

```bash
python3 -m venv --system-site-packages .venv-dinov2
.venv-dinov2/bin/python -m pip install -r src/dinov2_model/requirements-hardware.txt
```

Then install PyTorch. For CUDA:

```bash
.venv-dinov2/bin/python -m pip install -r src/dinov2_model/requirements-gpu.txt
```

For CPU only, install the matching CPU build of PyTorch 2.7.0 instead. To reuse an existing environment:

```bash
export DINO_PYTHON=/absolute/path/to/your/environment/bin/python
```

**2. ROS dependencies.** The requirements files do not install ROS packages. Install those declared in the `package.xml` files separately (for example `rqt_image_view`, `image_proc`, `image_transport`, `cv_bridge`).

**3. Build the three ROS packages:**

```bash
bash scripts/build.sh
```

This runs `colcon build --symlink-install` for `dinov2_model`, `turtlebot3_autorace_camera` and `turtlebot3_autorace_mission`.

The model files needed for inference are included in the repository: the DINOv2-small backbone, the teacher and baseline heads and the k-means cluster centres (about 90 MB in total).

---

## Running on the robot

Every script in `scripts/` sources `scripts/env.sh`, which sets up ROS Humble, this workspace and `ROS_DOMAIN_ID` (default 30). Use one terminal per step.

**0. Robot side.** Bring up the TurtleBot3 and its camera. `config/robot_camera_20fps.yaml` is a reference `camera_ros` setting for 20 fps.

**1. Camera rectification (PC):**

```bash
bash scripts/camera.sh
```

This must publish `/camera/image_rect/compressed`.

**2. Perception:**

```bash
bash scripts/perception.sh
# GPU-accelerated configuration
bash scripts/perception.sh device:=cuda use_amp:=false use_cuda_graph:=true
# Reverse track direction (yellow line on the right)
bash scripts/perception.sh yellow_side:=right
```

**3. Viewer (optional):**

```bash
bash scripts/presentation.sh   # builds the three-panel view
bash scripts/view.sh           # opens it in rqt_image_view
```

The panels show the camera image, the segmentation and the lane tracking, joined by identical source timestamps.

**4. Controller, preview only (no motor commands):**

```bash
bash scripts/control.sh
```

**5. Driving.** Only after checking the preview on a clear track, with the robot supervised:

```bash
bash scripts/control.sh dry_run:=false cruise_speed:=0.22 turn_speed:=0.22 \
  single_boundary_speed:=0.22 partial_preview_speed:=0.22 acceleration:=0.40 \
  straight_hold:=0.15 startup_wait:=0.30 ownership_wait:=0.20
```

> **Safety:** run exactly one perception node and one controller at a time. Stop the controller before restarting perception. Do not launch a driving controller as part of unit or model checks.

### Perception launch arguments

| Argument | Values | Default | Meaning |
|---|---|---|---|
| `input_image_topic` | topic name | `/camera/image_rect/compressed` | Camera input |
| `head_profile` | `teacher`, `baseline` | `teacher` | Which trained head to load |
| `yellow_side` | `left`, `right` | `left` | Side of the lane the yellow line is on |
| `device` | `auto`, `cpu`, `cuda` | `auto` | Inference device |
| `use_amp` | `true`, `false` | `false` | FP16 autocast on CUDA |
| `use_cuda_graph` | `true`, `false` | `false` | CUDA-graph replay (needs CUDA FP32) |
| `mask_interpolation` | `nearest`, `bilinear` | `bilinear` | Mask reconstruction mode |
| `async_debug_images` | `true`, `false` | `true` | Render previews off the inference thread |
| `debug_image_rate_limit` | Hz | `5.0` via `perception.sh` | Preview rate cap |
| `config` | file path | none | Extra parameter YAML (node key `/**/dinov2_model`) |

Parameters are fixed at start-up; restart the node to change them. The full parameter set with comments is in `src/dinov2_model/config/dinov2_model.yaml`. Two optional overlays are provided: `patch_masks.yaml` (blocky patch masks) and `previous_postprocessing.yaml` (earlier clean-up and ROI).

### Checking a single image without ROS

```bash
python3 src/dinov2_model/tools/offline_check.py --image frame.png --out out_dir \
  --profile teacher --yellow-side left
```

Run it from an environment where `dinov2_model` is importable.

---

## ROS interface

**Input:** `/camera/image_rect/compressed` (`sensor_msgs/CompressedImage`).

**Perception outputs:**

| Topic | Type | Meaning |
|---|---|---|
| `/detect/lane` | `std_msgs/Float64` | Lane centre, 0–1000, image centre = 500 |
| `/dinov3_preview/lane_state` | `std_msgs/UInt8` | 0 none, 1 yellow only, 2 both, 3 white only |
| `/dinov3_preview/yellow_line_reliability` | `std_msgs/UInt8` | Yellow row coverage, 0–100 |
| `/dinov3_preview/white_line_reliability` | `std_msgs/UInt8` | White row coverage, 0–100 |
| `/dinov3/lane_geometry` | `std_msgs/String` (JSON) | Source-stamped image-space geometry and validity |
| `/dinov3/status` | `std_msgs/String` (JSON) | Model identity, rates, timing, ages, errors |
| `/dinov3/image_presentation/compressed` | `CompressedImage` | Three-panel view (from `presentation_node`) |
| `/dinov3/image_lane_center/compressed` | `CompressedImage` | Overlay with centre and lookahead marker |
| `/dinov3/image_segmentation/compressed` | `CompressedImage` | Segmentation display |
| `/dinov3/image_overlay/compressed` | `CompressedImage` | Mask and curves on the camera view |
| `/dinov3/yellow_mask/compressed`, `/dinov3/white_mask/compressed` | `CompressedImage` | Binary masks |

> The `/dinov3/...` topic names are kept for compatibility with earlier work. The package runs the **DINOv2** model.

Debug images are encoded only while something subscribes to them. The package never publishes `/cmd_vel`.

Quick checks:

```bash
ros2 topic echo /dinov3/status
ros2 topic hz /detect/lane
```

---

## Adaptive controller

Located in `src/turtlebot3_autorace/turtlebot3_autorace_mission/`:

| File | Role |
|---|---|
| `control_lane_adaptive.py` | ROS node: topics, motor-ownership checks, status |
| `adaptive_lane.py` | Pure steering and speed policy (`AdaptiveSettings`, `AdaptiveLane`) |
| `launch/control_lane_adaptive.launch.py` | Launch file; every setting is a launch argument |
| `control_lane.py`, `control_lane.launch.py` | Original AutoRace controller, kept for comparison |

**Steering.** A proportional-derivative law acts on the lookahead error, with a filtered error rate, a short prediction term, a near-row correction and preview terms (image bend and heading) taken from the centre-line samples in `/dinov3/lane_geometry`. Gains grow with turn risk.

**Speed.** Speed is the minimum of several limits: a schedule that blends from `cruise_speed` to `turn_speed` with turn risk, wheel speed, angular speed, lateral acceleration, image latency, single-boundary and partial-preview caps, and a near-border cap. Acceleration is rate-limited.

**Guards.**

- Output is zero when the lane is stale (`lane_timeout` 0.35 s), the source image is older than 0.8 s, the error reaches `stop_error` (400 units) or an external limit is zero.
- A lane dropout shorter than `dropout_grace` (0.16 s) is bridged at reduced speed; anything longer stops the robot.
- It refuses to drive if another publisher exists on `/cmd_vel`, if there is not exactly one TurtleBot motor subscriber, or if more than one geometry publisher is present.
- A latched emergency stop is available on `/control/adaptive_emergency_stop` (`std_msgs/Bool`).
- Zero commands are published on shutdown.

**Topics:**

| Topic | Type | Meaning |
|---|---|---|
| `/dinov3/lane_geometry` | in, `String` | Lane geometry from perception |
| `/odom` | in, `Odometry` | Measured speed for status |
| `/control/max_vel` | in, `Float64` | Optional external speed limit |
| `/avoid_active` | in, `Bool` | Pauses lane following during obstacle avoidance |
| `/control/adaptive_preview_cmd_vel` | out, `Twist` | Command that would be sent (always published) |
| `/cmd_vel` | out, `Twist` | Motor command, only with `dry_run:=false` |
| `/control/adaptive_lane_status` | out, `String` (JSON) | Detailed controller state |
| `/control/adaptive_lane_summary` | out, `String` | One-line summary |

The original AutoRace controller can also consume `/detect/lane` directly:

```bash
ros2 launch turtlebot3_autorace_mission control_lane.launch.py
```

This command can move the robot immediately and does not stop if perception stops. Use it only under supervision. Speed profiles of the original controller are described in `src/turtlebot3_autorace/turtlebot3_autorace_mission/README_speed_control.md`.

---

## Training your own head

The training pipeline lives in `research/experiment2/src/`. The scripts import `lane_common`, so run them from `research/experiment2`. Frames and data are not bundled (`research/experiment2/data/` is git-ignored); bring your own recordings.

```bash
cd research/experiment2
pip install -r requirements.txt   # rosbags, opencv-python, numpy, scikit-learn, torch, transformers
```

**1. Extract frames from bags.** Each bag becomes one session, usually one lighting condition. ROS 1 and ROS 2 bags are supported, with no ROS install required:

```bash
python src/extract_frames.py --bags bags/day bags/night --out data/frames --hz 3
```

**2. Split** each session's frames randomly into train, validation and test (70 / 20 / 10, fixed seed). The output keeps one sub-folder per session, which the later scripts expect:

```bash
python src/split_dataset.py data/frames dataset
```

**3. Cluster DINOv2 patch features** across all sessions, without labels, and look at the preview images to find the cluster that follows the lane lines (cluster 4 in the shipped model):

```bash
python src/dino_cluster.py --frames dataset/train --out data/dino --k 8
```

**4. Make pseudo-masks.** Inside the line cluster, `teacher_masks.py` separates yellow from white per pixel (CLAHE, Lab *b\** with an adaptive Otsu threshold for yellow, a top-hat of *L* for white). A colour is accepted only if it separates clearly from the rest, so a frame without a yellow line does not produce one. Then convert to patch masks:

```bash
python src/teacher_masks.py --frames dataset/train --kmeans data/dino --line-cluster 4 --out data/teacher_train
python src/teacher_to_patches.py --masks data/teacher_train/masks --out data/teacher_train_patch
```

A simpler, cluster-only alternative that needs no colour rules is `dino_lines.py`.

**5. Train the head** on frozen backbone features:

```bash
python src/train_head_gate.py train --frames dataset/train --masks data/teacher_train_patch \
    --kmeans data/dino --out data/head
```

Training uses two differently degraded views of every frame per step (exposure, gamma, contrast, colour cast, uneven shadows, noise, motion blur) plus left-right mirroring. Both views must match the pseudo-mask, and their predictions must agree with each other through a consistency loss. Other details: class-weighted cross-entropy with label smoothing 0.1, AdamW with a one-cycle schedule (lr 2e-3), 15 epochs, batch size 16 and hidden width 128 by default. The last epoch is kept, so the score is not tuned on the evaluation frames.

**6. Predict and score:**

```bash
python src/train_head_gate.py predict --head data/head/head.pt --frames dataset/test \
    --out data/head_test/masks --gate-kmeans data/dino --gate-cluster 4
python src/eval_masks.py --gt data/gt --pred data/head_test/masks --pred-kind patch --roi-top 0.4
```

`eval_masks.py` reports tolerant precision, recall and F1 per colour, plus how often yellow and white are swapped. For ground truth, label a few dozen frames by clicking along the lines with `python src/label_eval.py --frames dataset/test --out data/gt`. Never train on these frames.

`check_gate.py` shows one frame with the gate off and with each cluster used as the gate, which helps when choosing the line cluster. `train_head.py` is the same training script without the gate option.

**7. Deploy.** Copy `head.pt` and the `data/dino` folder into `src/dinov2_model/models/`, update `head`, `head_sha256` and `gate_kmeans` in `config/dinov2_model.yaml`, and add the new hashes to `models/provenance.json`. The node refuses to start if the head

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
  <a href="#repository-structure">Structure</a> •
  <a href="#at-a-glance">At a glance</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#pipeline">Pipeline</a> •
  <a href="#method">Method</a> •
  <a href="#results">Results</a> •
  <a href="#discussion">Discussion</a> •
  <a href="#installation">Installation</a> •
  <a href="#running-on-the-robot">Run</a> •
  <a href="#training-the-head">Training</a> •
  <a href="#limitations">Limitations</a> •
  <a href="#future-work">Future work</a>
</p>

> **Part I** (classical colour-threshold lane follower): [komaldm/Ros2-AutoRace-Lane-Follower](https://github.com/komaldm/Ros2-AutoRace-Lane-Follower)

---

## 📌 Project Overview

This project builds a complete perception-to-control pipeline for lane following on a **TurtleBot3 Burger**. The front camera is the only sensor. The robot drives around the lab track and stays between a **yellow** and a **white** line, including when the lighting changes.

Part I solved the task with colour thresholds, which are sensitive to lighting. Part II replaces that detector with a frozen DINOv2 vision model that is trained on unlabeled dataset. The hand-labeled dataset (only 26 frames from each folder of the dataset) is used for performance evaluation purpose. The perception node publishes `/detect/lane` on the same 0–1000 scale as Part I, so the original AutoRace controller still accepts it.

The system covers the usual stages of a mobile-robot navigation stack:

| Stage | What it does here | Where |
|---|---|---|
| Sensing and calibration | Front camera, calibrated and rectified before use | `turtlebot3_autorace_camera` |
| Perception | A frozen DINOv2 backbone and a small head find the yellow and white lines | [Method](#method) |
| Lane geometry | The line masks become a lane centre line and a lookahead error | [Method](#method) |
| Control | An adaptive PD controller turns the error into linear and angular velocity on `/cmd_vel` | [Adaptive controller](#adaptive-controller) |
| Middleware | Separate ROS 2 nodes for perception, control and viewing, connected by topics | [ROS interface](#ros-interface) |
| Safety and timing | Stale-frame checks, speed limits and a preview mode that is on by default | [Adaptive controller](#adaptive-controller) |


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
│   └── turtlebot3_autorace/
│       ├── turtlebot3_autorace_mission/   Adaptive and original lane controllers
│       └── turtlebot3_autorace_camera/    Camera calibration and rectification
└── research/experiment2/src/       Self-supervised training pipeline
```

The two helper packages come from the ROBOTIS [turtlebot3_autorace](https://github.com/ROBOTIS-GIT/turtlebot3_autorace) project, with the adaptive controller added on top.

---

## At a glance

| Aspect | Result | Basis |
|---|---|---|
| Hand labels used for training | 0 | Pseudo-masks from DINOv2 clusters and colour rules |
| Trainable / frozen parameters | 345,219 (head) / 22,056,576 (backbone) | Counted from the architecture and checkpoint |
| Mean lap time | 38.9 s over 3 laps (37 to 40 s per lap) | Team-timed, not logged |
| Off-track events | None observed | Team observation, not logged |
| Lighting | Same behaviour with lights on, lights off, dim light and extremely bright light | Lights on and off scored; dim and bright observed |
| Segmentation F1 (yellow / white) | 0.84 / 0.88 | 26 hand-labelled frames, 2.5 % tolerance |
| Lane-centre error | 5.3 px mean (0.7 % of image width) | 26 hand-labelled frames |
| Detector throughput | 28.00 FPS (FP32, RTX A4000) |

Details and limits are in [Results](#results), [Discussion](#discussion) and [Limitations](#limitations).

---

## Dataset

The data was recorded with the robot's front camera on the lab's TurtleBot3 AutoRace track. Each recording is one session with its own lighting and driving direction.

<p align="center">
  <img src="assets/lab_track_example.jpg" width="340" alt="Camera view of the lab track">
</p>

*Camera view of the lab track: yellow line on the left, white line on the right.*

| Item | Detail |
|---|---|
| Track | TurtleBot3 AutoRace lane in the lab, with a yellow and a white line |
| Camera | 800 × 600 px, rectified |
| Sessions | 13, with the lab lights on and off and in both driving directions |
| Split | Frames are split at random within each session: 70 % train, 20 % validation, 10 % test (fixed seed) |
| Training labels | None. Pseudo-masks come from DINOv2 clusters and colour rules |
| Evaluation labels | 26 hand-labelled frames, two per session, used only for scoring |

Frames and recordings are not bundled with the repository (see [Training the head](#training-the-head)).

---

## Pipeline

From camera image to motor command. Purple marks the frozen network, blue marks the robot's input and output. Each stage is described in [Method](#method).

```mermaid
flowchart TB
    subgraph R1["1 · Capture and crop"]
        direction LR
        A["📷 Camera"] --> B["Rectified image<br/>/camera/image_rect/compressed"] --> C["Crop top 40 %<br/>resize to 560 px wide"]
    end
    subgraph R2["2 · Features and segmentation"]
        direction LR
        D["Frozen DINOv2-small<br/>384-d features, 14×14 px patches"] --> E["Conv head<br/>background / yellow / white"]
        D --> F["k-means cluster gate<br/>keep cluster 4 only"]
        E --> G["Gated patch masks"]
        F --> G
        G --> H["Mask clean-up<br/>+ white-line refinement"]
    end
    subgraph R3["3 · Geometry and control"]
        direction LR
        I["Bilinear reconstruction<br/>to native-resolution masks"] --> J["Lane geometry<br/>boundary fits → centre line<br/>→ lookahead error"]
        J -->|"/detect/lane<br/>/dinov3/lane_geometry"| L["Adaptive controller"]
        L --> M["/cmd_vel"]
    end
    R1 --> R2 --> R3

    classDef frozen fill:#6A5ACD,color:#ffffff,stroke:#4B3F9E
    classDef robot fill:#00AEEF,color:#ffffff,stroke:#0086B8
    class D frozen
    class A,M robot
    style R1 fill:none,stroke:#8b949e,stroke-dasharray:4 4
    style R2 fill:none,stroke:#8b949e,stroke-dasharray:4 4
    style R3 fill:none,stroke:#8b949e,stroke-dasharray:4 4
```

---

## Method

Each stage of the [pipeline](#pipeline) is described here.

### 1. Feature Extraction

`dinov2_model/lane_common.py` processes the camera images and extracts visual features using a pretrained **DINOv2-Small** model.

- Removes the top 40% of each image to focus on the road and lane markings.
- Resizes and prepares the remaining image for DINOv2.
- Extracts 384 visual features from each 14×14 image patch.
- Verifies the pretrained model weights using SHA256.
- Uses GPU acceleration (CUDA) for faster image processing.

### 2. Segmentation Head and Cluster Gate

The lane detection system uses two main components:

**Lane Segmentation (`dinov2_model/head_model.py`)**
- Reduces the extracted features from 384 to 128.
- Uses convolution layers to examine neighboring patches and identify lane markings.
- Predicts three classes for image segmentation.

![Effect of the cluster gate](assets/cluster_gate_ablation.png)

*Comparison of lane predictions with and without cluster filtering in a low-light image. Cluster 4 preserves most lane markings, while other clusters remove more lane information. Generated using `research/experiment2/src/check_gate.py`.*

### 3. Mask Clean-up

After detecting the lanes, the system cleans the predictions to make lane markings clearer and more continuous.

- **K-Means Clustering:** Groups similar image patches into 8 clusters. Cluster 4 is used to keep lane predictions, while predictions from other clusters are removed.
- **Colour Correction:** Groups connected patches and assigns the main lane colour (yellow or white) when at least 65% of the patches agree.
- **Noise Removal:** Fills small gaps between lane patches and removes isolated regions smaller than 3 patches.
- **White Lane Filtering:** Keeps white lane predictions only when confidence is at least 55%, is 10% higher than the other classes, and passes the cluster filter.
- **Smooth Lane Masks:** `mask_reconstruction.py` converts patch predictions into smooth, full-size images and repairs small breaks without introducing new lane detections.

### 4. Lane Geometry

`lane_geometry.py` uses the lower 45% of the camera image to calculate the lane center and guide the robot.

- **Lane Boundary Detection:** Detects yellow and white lane boundaries and follows their curves, including sharp turns.
- **Gap Handling:** Fills small gaps in lane markings (up to 24 image rows) when enough information is available. Larger gaps are ignored.
- **Both Lanes Visible:** Calculates the lane center as the midpoint between the two boundaries.
- **One Lane Visible:** Estimates the lane center using a fixed distance of 280 units from the visible boundary.
- **Lane Width Memory:** `lane_width_memory.py` temporarily remembers the last measured lane width for up to 1 second. It gradually returns to the fixed distance by 2 seconds if both boundaries remain unavailable.
- **Lane Center Output:** Calculates the lane center at 80% of the image height and converts it to a 0–1000 scale, where 500 represents the image center.
- **Track Direction:** Uses `yellow_side` (`left` or `right`) to select the track direction.


### 5. Freshness and safety checks

The node processes only the newest frame, rejects out-of-order or stale source timestamps (`maximum_source_age: 2.0` s), and suppresses lane output if another publisher exists on `/detect/lane`. Invalid frames publish an explicit invalid observation rather than a stale centre.

---

## Results

The results cover segmentation scores on 26 hand-labelled frames, lighting tests on the robot, team-timed laps and one fully logged hardware run.

### Live lane tracking

![Camera, segmentation and lane tracking panels](assets/lane_tracking_example.jpg)

*Three-panel view from `presentation.launch.py` (normal lighting): camera, segmentation (yellow and white boundary) and lane tracking. The green curve is the estimated lane centre, the dashed line is the image-centre target, and the HUD shows the signed image error, the commanded speed and the valid-lane rate. In this frame the error is +9 px, the command 0.20 m/s and the lane rate 16.4 FPS.*


### Live Lane Tracking

![Camera, segmentation and lane tracking panels](assets/lane_tracking_example.jpg)

*Real-time lane tracking under normal lighting conditions, showing three views:*

- **Camera View:** Original image captured by the TurtleBot3 camera.
- **Lane Segmentation:** Detected yellow and white lane boundaries.
- **Lane Tracking:** The green curve shows the estimated lane center, while the dashed line represents the image center.
- **Performance Information:** Displays the lane-center error (+9 pixels), robot speed (0.20 m/s), and lane detection rate (16.4 FPS).


![Hand-labelled evaluation frames](assets/hand_labelled_eval_frames.jpg)

*Hand-labelled evaluation frames from the same sessions (yellow: yellow line, magenta: white line), made with `label_eval.py`. They are used only for scoring, never for training.*

### Segmentation Accuracy

The trained teacher model (`models/head_teacher`) was evaluated using **26 manually labeled images**, with 2 images selected from each of the 13 recording sessions.

- **Model Evaluation:** The complete lane detection pipeline (`LaneDetector`) was evaluated using `research/experiment2/src/eval_pipeline.py`, the same pipeline used by the ROS2 node.
- **Evaluation Region:** Segmentation accuracy was measured in the lower 45% of each image, which is the area used for lane tracking.
- **K-Means Cluster Filtering:** Cluster 4 was used to keep relevant lane predictions and remove unwanted background regions.
- **Evaluation Scripts:** `train_head_gate.py predict` and `eval_masks.py` were used to evaluate the segmentation head with cluster filtering over the lower 60% of the image.



| Metric | Definition |
|---|---|
| Tolerant precision / recall / F1 | A pixel counts as correct if a pixel of the same colour in the other mask lies within 2.5 % of the image width. Suits thin lines labelled by clicking. |
| Strict IoU | Overlap divided by union of the two masks. On thin strokes it mostly reflects band width, so it reads low even for a well-placed line. |
| Dilated IoU | The same IoU after widening both masks by the tolerance. The fairer of the two IoU values. |
| Swapped | Share of true pixels of one colour that the prediction labels as the other colour. |
| Lane-centre error | Predicted minus label-derived centre at the lookahead row, in image pixels. This is the quantity the controller consumes. |
| Lane-state agreement | Whether prediction and labels agree on both lines, yellow only, white only or none. |

| Stage | Colour | Precision | Recall | F1 | Swapped |
|---|---|---|---|---|---|
| Head, no gate | yellow | 0.91 | 0.79 | 0.84 | 0.19 |
| Head, no gate | white | 0.64 | 0.99 | 0.78 | 0.00 |
| Head with cluster gate 4 | yellow | 0.94 | 0.75 | 0.84 | 0.11 |
| Head with cluster gate 4 | white | 0.88 | 0.87 | 0.88 | 0.00 |
| **Full pipeline (deployed)** | yellow | 0.96 | 0.75 | 0.84 | 0.04 |
| **Full pipeline (deployed)** | white | 0.96 | 0.81 | 0.88 | 0.00 |

- **The gate mainly helps the white line.** Without it the head fires on floor and background, and white precision is 0.64. With gate 4 it is 0.88, and yellow swaps fall from 0.19 to 0.11, at the cost of some white recall (0.99 to 0.87).
- **The clean-up stages add precision.** Both colours reach 0.96 precision and yellow swaps fall to 0.04, while F1 stays at 0.84 (yellow) and 0.88 (white). White recall drops a little further, to 0.81.
- **Yellow recall stays at 0.75 once the gate is on.** It is the weakest score (see [Limitations](#limitations)).

| Full pipeline | Strict IoU | Dilated IoU |
|---|---|---|
| Yellow | 0.29 | 0.54 |
| White | 0.30 | 0.58 |

**Lane-centre error and lane state** (full pipeline):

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

The reference centre comes from the hand labels run through the same geometry code, so the error shows how far mask differences move the centre. It is not an independent measurement of the true lane centre, and it differs from the driving error in the recorded run below, which measures where the robot's lookahead point sat relative to the image centre.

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

### Robustness to lighting

Besides the scored sessions, the system was run on the robot with the lab lights off, with dim light and under extremely bright light. It behaved the same way in every condition and completed the track each time. These runs are team observations; they were not recorded or scored.

| Lighting | How it was checked | Outcome |
|---|---|---|
| Normal lab lighting | Scored (lights-on sessions), driven, one run logged | Segmentation scores and the recorded run below |
| Lab lights off | Scored (lights-off sessions), driven | Segmentation scores above; same behaviour on the robot |
| Dim light | Driven | Same behaviour, track completed |
| Extremely bright light | Driven | Same behaviour, track completed |

### Driving performance

| Measure | Value | Basis |
|---|---|---|
| Mean lap time | 38.9 s over 3 laps | Team-timed |
| Lap times | 37 s to 40 s per lap (a 3 s range, 7.7 % of the mean) | Team-timed |
| Off-track events | None observed in any timed run | Team observation, not logged |
| Controller speed limit | 0.22 m/s, the TurtleBot3 Burger's maximum linear speed | `adaptive_lane.py` defaults |

Lap times and the absence of off-track events come from the team's own timing and observation. No lap markers were set in the logged run below, so these figures are not backed by a recording.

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

![Centre error, speed and latency over the run](assets/run_normal_lighting_performance.png)

*Top: signed lookahead error, with shading for yellow-only (amber), white-only (blue) and lane-lost (grey) intervals. Middle: commanded and wheel-odometry speed. Bottom: image-to-command latency. For about the first 7.5 s almost no valid lane was found (6 of 114 frames) and the commanded speed stayed near zero. The odometry spike above 1 m/s in the first second is a start-up artefact of the wheel odometry: the controller never commands more than 0.22 m/s.*

---

## Discussion

### Where DINOv2 helps

| Strength | Why it matters here | Shown in |
|---|---|---|
| No hand labels for training | Clusters of patch features find the line region and colour rules turn it into pseudo-masks, so nobody has to draw masks | [Dataset](#dataset), [Training the head](#training-the-head) |
| Very small trainable part | Only the head learns: 345,219 parameters, 1.6 % of the 22,056,576 frozen backbone parameters | [Training the head](#training-the-head) |
| Semantic gate | The k-means cluster separates lane paint from floor and background and removes most false lines | [Segmentation accuracy](#segmentation-accuracy) |
| High precision | Few false lines reach the geometry, so the lane centre stays stable | [Segmentation accuracy](#segmentation-accuracy) |
| Consistent behaviour in different lighting | Lights on, lights off, dim light and extremely bright light gave the same behaviour | [Robustness to lighting](#robustness-to-lighting) |
| Both driving directions | One launch argument (`yellow_side`) switches direction, with no retraining | [Segmentation accuracy](#segmentation-accuracy) |
| Accurate lane centre | The centre stays close to the hand-labelled centre | [Segmentation accuracy](#segmentation-accuracy) |

The head's parameters are counted from `head_model.py` with the checkpoint's hidden width of 128. The backbone's are counted from the safetensors header.

### Reading the lap time

| Question | Answer from the data |
|---|---|
| Does 38.9 s show a fast perception system? | Not by itself. In the logged run the robot averaged 0.149 m/s, about 68 % of its 0.22 m/s limit, and the limit is a property of the robot. If that run is representative, driving at the limit throughout would shorten a lap by at most about a third. Lap time here mostly reflects the speed policy. |
| What do the lap times show? | Repeatability: three laps within 37 to 40 s, with no departure from the track. That points to stable perception and steering at this speed. Three laps is a small sample. |
| Is it faster than the Part I detector? | Unknown. No lap time for the Part I detector on the same track is recorded here. |
| Which numbers are more informative? | Reliability (laps completed without leaving the track) and perception accuracy (F1 and centre error), which do not depend on the speed limit. |

---

## Requirements

| Component | Version / note |
|---|---|
| OS | Ubuntu 22.04 |
| ROS | ROS 2 Humble (system install; provides NumPy and OpenCV) |
| Python | 3.10 (system Python of Ubuntu 22.04) |
| PyTorch | `2.7.0+cu128` (CUDA 12.8) |
| Transformers | 4.57.1 |
| Pillow | 10.4.0 |
| GPU | NVIDIA RTX A4000 (used for development and benchmarks) |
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

Then install PyTorch with CUDA support:

```bash
.venv-dinov2/bin/python -m pip install -r src/dinov2_model/requirements-gpu.txt
```

To reuse an existing environment:

```bash
export DINO_PYTHON=/path/to/environment/bin/python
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
| `device` | `auto`, `cuda` | `auto` | Inference device |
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
| `adaptive_lane.py` | Steering and speed policy |
| `launch/control_lane_adaptive.launch.py` | Launch file; every setting is a launch argument |
| `control_lane.py`, `control_lane.launch.py` | Original AutoRace controller, kept for comparison |

The controller reads `/dinov3/lane_geometry` and publishes `/cmd_vel`. A PD law steers on the lookahead error, and speed is limited by turn risk, image latency and distance to the lane border, up to 0.22 m/s. The robot stops when the lane is lost.

**Safe by default.** Perception never publishes motion commands. The controller starts in preview mode, publishes to `/control/adaptive_preview_cmd_vel` and sends commands to the motors only when started with `dry_run:=false`.

---

## Training the head

The pipeline is in `research/experiment2/src/` and runs from `research/experiment2`. Recordings are not included in the repository.

```bash
cd research/experiment2
pip install -r requirements.txt   # rosbags, opencv-python, numpy, scikit-learn, torch, transformers
```

**1. Extract frames** from ROS bags (one bag per session):

```bash
python src/extract_frames.py --bags bags/day bags/night --out data/frames --hz 3
```

**2. Split** each session into train, validation and test (70 / 20 / 10, fixed seed):

```bash
python src/split_dataset.py data/frames dataset
```

**3. Cluster** DINOv2 patch features without labels, then pick the cluster that follows the lane lines (cluster 4 in the shipped model):

```bash
python src/dino_cluster.py --frames dataset/train --out data/dino --k 8
```

**4. Make pseudo-masks.** `teacher_masks.py` separates yellow and white inside the line cluster with colour rules, and `teacher_to_patches.py` converts the masks to the patch grid:

```bash
python src/teacher_masks.py --frames dataset/train --kmeans data/dino --line-cluster 4 --out data/teacher_train
python src/teacher_to_patches.py --masks data/teacher_train/masks --out data/teacher_train_patch
```

**5. Train the head** on frozen backbone features. Settings: 15 epochs, batch size 16, AdamW, learning rate 2e-3, label smoothing 0.1. Two degraded views of each frame must match the pseudo-mask and agree with each other (consistency loss). The last epoch is kept, with no checkpoint selection on the evaluation frames.

```bash
python src/train_head_gate.py train --frames dataset/train --masks data/teacher_train_patch \
    --kmeans data/dino --out data/head
```

**6. Predict and score** against the hand-labelled frames, which are used for scoring only:

```bash
python src/label_eval.py --frames dataset/test --out data/gt
python src/train_head_gate.py predict --head data/head/head.pt --frames dataset/test \
    --out data/head_test/masks --gate-kmeans data/dino --gate-cluster 4
python src/eval_masks.py --gt data/gt --pred data/head_test/masks --pred-kind patch --roi-top 0.4
```

**7. Deploy.** Copy `head.pt` and `data/dino/` into `src/dinov2_model/models/`, update `head`, `head_sha256` and `gate_kmeans` in `config/dinov2_model.yaml`, and add the new hashes to `models/provenance.json`. The node refuses to start if the head checksum does not match.

---

## Limitations

| Area | Limitation | Effect |
|---|---|---|
| Patch resolution | Masks come from 14 px patches. Yellow recall is 0.75 | About a quarter of the yellow line pixels are missed, most likely thin or distant segments (not analysed separately). The geometry interpolates short gaps (up to 24 rows) |
| Colour confusion | 4 % of yellow pixels are labelled white overall, and 20 % in the worst session (`bag_lights_on_2`) | The geometry assigns boundaries by colour, so swapped pixels land on the wrong boundary |
| Latency | Median 348 ms and 95th percentile 507 ms from image to command in the logged run. Timestamp ages include camera and PC clock differences and exclude motor response | Steering reacts to an older view of the track. The controller uses preview steering and age limits, and latency probably limits safe speed (not tested). The figure is not true motor latency |
| Compute | 22.4 M parameters. Throughput was measured on one GPU (RTX A4000) only | Other hardware is untested |
| Pseudo-labels | The head learns from noisy targets (see the pseudo-mask overview) | Errors in the teacher masks carry into the head |
| Frozen features | The backbone is never adapted to this track; only the head learns from it | Details that the generic features do not encode cannot be recovered by the head |
| Setup | Perception and controller settings were tuned for one track and one robot. The gate cluster was chosen by looking at cluster previews | A new setup needs retuned thresholds, offsets and speeds, and a new gate cluster |
| Camera | The pipeline expects a calibrated, rectified image. The reference robot camera configuration targets 20 fps | Other cameras need their own calibration |
| Units | All errors are image-space values, not calibrated cross-track distances in metres | Errors cannot be read as centimetres from the lane centre |
| Test set | 26 frames from 13 sessions, not bundled with this repository. The train, validation and test split is random within each session, so frames next to a test frame were seen in training | Scores may be slightly optimistic for a new track. Per-session differences of a few hundredths are noise. Others cannot repeat the scores without making their own labels |
| Closed-loop evidence | Logged driving metrics exist for one normal-light run (67.7 px mean absolute lookahead error). Completion and border contacts were not labelled. The lap times, the absence of off-track events and the lights-off, dim and bright runs are team observations | These figures are not independently checkable |
| No baseline | No lap time, centre error or off-track count exists here for the Part I detector on the same track | The project cannot claim to be faster or more accurate than Part I |

---

## Future work

| Priority | Item | Why | Done when |
|---|---|---|---|
| 1 | Run the Part I classical detector on the same track and frames | Gives the missing baseline for the claim that DINOv2 helps | Same metrics for both detectors, with `eval_masks.py --pred-kind full` for the masks |
| 2 | Record lights-off, dim and bright runs with lap markers, for example `scripts/record.sh --lighting dim --interactive-lap` (and `--lighting bright`) | The lighting tests and lap times are observations, not recordings | Lap time, valid-lane share and centre error for each lighting condition |
| 3 | Build a larger test set in which whole sessions are held out from training | Removes the within-session leakage and gives tighter confidence in the scores | Hand-labelled frames from sessions never used for training, with scores per session |
| 4 | Reduce latency, for example with FP16, TensorRT or a lower input resolution | Latency probably limits safe speed | Median image-to-command latency below the logged 348 ms |
| 5 | Sharpen thin-line boundaries, for example with a lightweight refinement stage guided by colour or edges | Yellow recall is 0.75 because of the 14 px patch grid | Yellow recall above 0.75 with precision at or above 0.96 |
| 6 | Choose the gate cluster automatically, for example by overlap with the colour-rule masks | The manual choice blocks use on a new track | The right cluster is found without inspection on a new session |
| 7 | Measure cross-track error in metres, with floor markings or motion capture | All current errors are in image pixels | Error reported in centimetres and compared with the pixel error |
| 8 | Add a small confidence output or temporal filtering to the lane state | Three of 26 labelled frames disagree on lane state | Fewer state mismatches on the labelled set, with no new off-track events |

---

## Licenses and credits

- **DINOv2** by Meta AI, via the `facebook/dinov2-small` checkpoint (Apache-2.0). The bundled model card is in `src/dinov2_model/models/dinov2-small/`.
- **TurtleBot3 AutoRace** by ROBOTIS (Apache-2.0): `turtlebot3_autorace_camera` and `turtlebot3_autorace_mission` build on it.
- The `dinov2_model` package is licensed under MIT and Apache-2.0. See `src/dinov2_model/NOTICE`, `LICENSE-MIT` and `LICENSE-APACHE`; retain these when redistributing.

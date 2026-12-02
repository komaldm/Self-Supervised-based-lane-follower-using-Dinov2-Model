> Current source-workspace instructions: `../../DINO_WORKSPACE.txt`. The presentation viewer is launched separately with `presentation.launch.py`; the older presentation/controller sections below are historical development notes.

# DINOv2 second-experiment hardware perception

## Project presentation: lighting robustness and speed

The default `visualization_style: presentation` uses a two-line overlay: named
tracking state, native-pixel image-center error, commanded linear speed and actual
valid lane-output FPS. Device/precision labels, numeric state IDs and reliability
details are omitted. Missing or stale controller telemetry shows `--`; preview-only
commands are labeled as previews. A lost center never displays zero error as if
the robot were centered. A labeled magenta ROI, dashed reference and green center curve
keep the camera scene visible. Use `visualization_style:=debug` when launching
perception to restore the detailed engineering view.

After restarting DINO, view the compact overlay or the exactly matched three-panel
camera / segmentation / lane view in separate sourced PC terminals:

```bash
ros2 run rqt_image_view rqt_image_view /dinov3/image_lane_center/compressed
ros2 run rqt_image_view rqt_image_view /dinov3/image_presentation/compressed
```

The three-panel output is rendered only when subscribed. It uses the same source
image and mask for all panels and stays in the asynchronous preview worker.
Segmentation, lane geometry, gains, speed limits and motor commands are unchanged
by the presentation update. The adaptive controller adds diagnostic timestamps
for its actual image-to-command publication interval. This is not motor-response
latency; clock alignment still matters. Older recordings are explicitly labeled
as an image-age proxy rather than exact command-publication latency.

The standalone presentation is `/home/masters/autorace_presentation_ws/presentation/index.html`.
It includes an SVG/PNG pipeline figure, recorded image examples, speed/error/delay
plots, a lighting comparison, CSV/JSON results and a short visualization preview.
The downloadable ZIP packages the page and assets. The approximately 40-second
lap is team-reported; historical captures are not automatically interpreted as
laps. Normal, dim and bright conditions are marked tested from the team's report,
with quantitative per-condition results pending until recordings are labeled.

Record each lighting trial with this read-only tool. It never starts a controller
or publishes motion commands. Press Enter at the actual start and finish line:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
cd /home/masters/autorace_presentation_ws
python3 src/dinov2_model/tools/record_presentation.py \
  --lighting normal --interactive-lap --seconds 60
```

Repeat with `--lighting dim` and `--lighting bright`. The recorder saves labeled
metrics, source/receipt timestamps, optional manual lap marks, performance plots
under `plots/performance.png` and `plots/performance.svg`, and a time-correct
onboard MP4 under `presentation/recordings/`. Missing video intervals show a stale
preview message instead of retaining an apparently live speed display. Camera
FPS is measured at the rectified model input. ROI image luminance is an image
brightness proxy, not an ambient lux measurement. Use `--no-video` for metrics only.

Rebuild the presentation, including newly saved recordings:

```bash
python3 src/dinov2_model/tools/build_presentation.py
```

If known, tag historical captures with `--lighting-map /path/to/map.json`, whose
keys are recording names and values are `normal`, `dim` or `bright`. No lighting
condition is guessed from exposure or brightness. The initial video preview is
explicitly a slideshow of recorded frames, not a driving lap. A synchronized
external/onboard video requires actual external footage and an operator-provided
offset. Pass `--external-video /path/to/video.mp4 --external-offset 2.5` to the
recorder or report builder; the offset is the external-video time corresponding
to the onboard recording start. Do not use lap time alone to infer alignment.

Plots and tables report image-space error separately from lane availability, and
do not claim physical cross-track accuracy, border clearance or segmentation IoU.
Completion/contact counts stay unlabeled unless recorded by the operator.

## Adaptive AutoRace controller and GPU profile (November 30)

The new controller is a separate executable/launch in `turtlebot3_autorace_mission`:
`control_lane_adaptive.py` and `control_lane_adaptive.launch.py`. The original
`control_lane.py`, its launch and previous speed profiles are unchanged.

The controller uses `/dinov3/lane_geometry`, which contains the same 0–1000
lookahead center published on `/detect/lane`, plus source timestamps and
near/far centerline samples. It retains AutoRace's proportional steering sign,
adds filtered time-based damping and bounded preview/prediction terms, and
converts steering to commanded curvature before applying speed/wheel limits.
Image-space bend/heading cues anticipate turns; they are not calibrated road
curvature or centimetres of cross-track error.

Speed rises on stable straight evidence and falls with previewed turns, center
error, error growth, old images or low lane-update rates. Acceleration is ramped;
reductions enforce the new envelope immediately. Stale geometry, sustained lane loss,
an emergency stop, or an active avoidance request commands a stop. Single-boundary
tracking and missing preview have separate lower speed caps. A stale stream is
not made fresh by `/control/max_vel` messages or repeated source timestamps.

The Burger's published translational limit is 0.22 m/s
([ROBOTIS specifications](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/#hardware-specifications)).
This is a hardware ceiling, not a verified track speed. The default cruise ceiling
is 0.22 m/s. The controller may
command less when its evidence or wheel-motion limits require it. No code can
guarantee zero lane error at maximum speed from these uncalibrated observations;
the maximum reliable track speed needs supervised moving measurements.

### Turn-tracking and speed revision

The controller now uses actual supported rows when the exact 0.94 near row is
missing. Three supported rows retain the full preview, and two supported rows
have a separate configurable partial-preview cap. A line with a small image slope no longer stays
under the old 75% straight-speed cap solely because its heading exceeds 9 units.
Heading now also contributes directly to steering, with nearer-center feedback
and a corner-only proportional boost; the baseline straight proportional gain
is unchanged. Far preview cannot cancel more than 25% of the feedback correction
when the near-image margin guard is active.

The current nominal turn target is 0.14 m/s and the one-boundary cap is 0.15 m/s. When
near-image error reaches 160 units or a supported two-boundary offset exceeds
20% of the observed lane width, a 0.06 m/s recovery cap takes precedence. These
are image-space heuristics, not calibrated robot-body clearance. Border contact
is not ruled out by stationary or software tests; moving track data is required.
No model, segmentation, camera ROI, original AutoRace controller or motor limits
were changed for this revision. The straight ceiling remains 0.22 m/s.

### Startup and stop diagnostics

Current defaults retain the operator's cruise speed 0.22 m/s, single-boundary
cap 0.15 m/s, partial-preview cap 0.20 m/s and acceleration 0.30 m/s².
The invalid 0.27 m/s turn default was corrected to 0.14 m/s: turn speed must not
exceed cruise speed, and cruise speed must not exceed 0.22 m/s.

Discovery and ownership waits now default to 0.30 and 0.20 seconds, respectively,
and are exposed as `startup_wait` and `ownership_wait` launch arguments. Process
startup, receiving valid fresh geometry, and acceleration still take additional
time; shortening these waits does not bypass readiness checks.

The console reports `WAIT`, `DRIVE ACTIVE` and `STOP` transitions. Stop messages
include center error, near error, source/receipt age and any rejected lane reason.
The full status retains the same evidence even while stopped. An absolute center
error of 400 or greater stops motion, as do stale or invalid lane estimates outside
the bounded missing-boundary allowance described below.
Place the robot between the boundaries with the controller stopped before
restarting after lane loss; do not raise the stop threshold to conceal lane loss.

The stationary November 30 audit recorded valid center errors of 461–499 units
and intermittent invalid lanes. This explains why that view cannot authorize
motion, but no moving stop event was captured in that audit. A recovery from an
extreme-error stop resets derivative feedback rather than causing a steering spike.

### Brief missing-boundary frames on turns

The last operator driving log showed several 40–100 ms stops caused by
`insufficient current boundary evidence`, followed by a restart from 0.006 m/s.
The controller now bridges only that missing-boundary reason for at most
`dropout_grace` (default 0.16 seconds) measured from the last valid receipt.
It retains the previous curvature and reduces speed to at most `dropout_speed`
(default 0.12 m/s), without resetting acceleration on a successful brief recovery.
Repeated invalid frames cannot extend the allowance or refresh the source stamp.
Additional commanded travel during the allowance is at most 0.0192 m with these
defaults; the existing source-age and blind-travel limits also apply.

Bridging requires recent motion, a supported preview, center error below 150 units
and no near-border guard. Unsupported in-frame centers, contradictory geometry,
stale/future images, multiple publishers, avoidance and emergency stops retain
their stop behavior. Longer boundary loss stops; the change cannot eliminate
pauses caused by genuine lane loss. Set `dropout_grace:=0.0` to restore immediate
stops for all invalid frames. Model weights, masks, ROI and original AutoRace code
are unchanged. Status includes `dropout_active`, `bridged_dropout_frames` and
`short lane dropout` as the limiting reason during the allowance.

Stop the old controller before restarting; the following keeps the operator's
current requested speed settings while enabling the bounded allowance:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch turtlebot3_autorace_mission control_lane_adaptive.launch.py \
  dry_run:=false cruise_speed:=0.22 turn_speed:=0.20 \
  single_boundary_speed:=0.15 partial_preview_speed:=0.20 \
  acceleration:=0.30 startup_wait:=0.30 ownership_wait:=0.20 \
  dropout_grace:=0.16 dropout_speed:=0.12
```

### Current-frame lane fitting across small gaps

The perception estimator now fits robust local quadratics instead of rejecting
curved, valid boundary rows against one global quadratic. It interpolates only
short holes bracketed by current detections on both sides, with sufficient local
support and bounded fit residual. This avoids losing the lookahead center or
switching to a single-boundary offset solely because one patch row is missing.

`maximum_boundary_gap: 24.0` is measured at image height 480, so it permits up to
30 missing rows at the current 600-pixel height. `boundary_gap_fit_error: 8.0`
scales with width 640, giving a 10-pixel residual tolerance at width 800. At most
15% of ROI rows may be inferred, and inferred rows contribute half the confidence
of observed rows. The fit cannot extend past observed endpoints, bridge a large
hole, cross an opposing class at its inferred center, or leave the ROI.

Weights, cluster gate 4, white thresholds, semantic masks, ROI and controller stop
conditions are unchanged. Fitted boundary and center curves may cross a small
mask hole; the mask topics continue to show actual segmentation. The overlay
reports `fitted gap rows Y... W...`; `/dinov3/lane_geometry` adds
`spatial_gap_repair` with per-color inferred row counts and a lookahead flag.
Source timestamps and freshness checks remain intact. Set
`maximum_boundary_gap: 0.0` in an override YAML to restore the old global fit and
strict support checks. The launch accepts that YAML through `config:=...`.

Restart perception after building; a running Python node retains its loaded
code. No change to the operator's controller launch command is required.

The saved-mask replay preserved all 15 existing usable estimates and recovered
all 10 cases with separately simulated 20-pixel lookahead holes (old estimator:
0/10). These are regression results, not a moving-track accuracy measurement.
Large holes and unsupported endpoints still reject the lane. Reports are in
`log/autorace_tuning/spatial_gap_*`.

### Smooth transitions between one and two boundaries

With `track_single_boundary_width: true`, perception remembers only the width
profile from recent fresh frames containing both boundaries. A currently detected
single boundary uses that row-dependent width to reduce the jump caused by the
fixed 280-unit fallback offset. This keeps the published center, geometry and
rqt overlay consistent. The state remains single-boundary, and the width field
remains unavailable as a current measurement. No missing lane is made valid.

The correction is limited to 60 of the legacy 1000 image units. It retains full
weight for one second of source time, fades to zero over the next second, and
does not extrapolate past supported rows. Stale/nonexclusive perception and camera
identity changes clear the width history. Large-error or invalid current lanes
retain their stop behavior. The original offset is used when no recent usable
width exists. Disable this behavior with `track_single_boundary_width: false` in
an override YAML. `/dinov3/lane_geometry` and the latest perception status report
`single_boundary_width`, including correction, age and the original image error.

The adaptive controller now resets only its derivative estimate when the valid
boundary source changes between states 1, 2 and 3. It retains current proportional
feedback, acceleration state and all speed/stop limits; the switch does not
trigger a new acceleration ramp. Same-state motion still contributes derivative
feedback. The original AutoRace controller remains available separately.

The saved November 30 run contained 35 valid source switches. An offline replay
with width profiles reconstructed from recorded row samples reduced the median
center jump from 65 to 17 units. The commanded mean speed changed only slightly;
this is evidence of smoother estimation, not a prediction of a faster lap. The
comparison is under `log/autorace_tuning/single_boundary_transition_replay.json`.

Restart both perception and adaptive control to load the change. For the next
operator test, the current 0.22 m/s straight/turn ceilings and 0.40 m/s² ramp may
be retained with `single_boundary_speed:=0.19` in place of 0.17. Wheel, near-border,
latency and lane-loss limits still take precedence. No physical driving test was
performed by the agent.

The detailed status now includes near error, heading/preview/feedback terms and
measured angular velocity. The short summary is designed to fit normal echo
output. The earlier pasted status was truncated before the fields needed to
identify the physical cause of outside drift. From a sourced terminal:

```bash
ros2 topic echo /control/adaptive_lane_summary --field data
ros2 topic echo /control/adaptive_lane_status --field data --full-length
```

For a full moving diagnostic record, run this on the PC while the operator runs
a supervised track test. The recorder only subscribes; it never starts or drives
the robot. Stop it with Ctrl+C or wait 60 seconds:

```bash
python3 /home/masters/autorace_presentation_ws/src/turtlebot3_autorace/turtlebot3_autorace_mission/tools/record_adaptive_run.py --seconds 60
```

It saves full geometry, controller status, command and odometry messages under
`log/autorace_tuning/adaptive_run_*.json`. This allows commanded versus measured
yaw and near versus lookahead error to be compared without the echo truncation.

Build on the PC:

```bash
cd /home/masters/autorace_presentation_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select dinov2_model turtlebot3_autorace_mission
```

Keep the robot camera, bringup and PC intrinsic pipeline running. Stop other
DINO instances before this perception command. The FP32 GPU profile uses a
cached CUDA graph for the backbone and renders subscribed previews at 5 Hz:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch dinov2_model dinov2_model.launch.py \
  python_executable:=/home/masters/turtlebot3_ws/.venv-dinov2-gpu/bin/python \
  device:=cuda use_amp:=false use_cuda_graph:=true \
  input_image_topic:=/camera/image_rect/compressed \
  async_debug_images:=true debug_image_rate_limit:=5.0
```

Weights, gate 4, ROI 0.55, training width and FP32 precision are unchanged. The
ordinary model launch still defaults to `use_cuda_graph:=false`. Graph execution
requires CUDA FP32, keeps one cached input shape, and recaptures on shape changes.
`/dinov3/status` reports `runtime.cuda_graph` and `runtime.cuda_graph_captures`.
The model's image label is detector compute FPS. A 5 Hz image topic is the preview
cap, not the neural or lane-output rate. Use `/detect/lane` for valid control rate.

The stationary live comparison on this PC measured 16.4 lane updates/s with the
old eager/10 Hz-preview profile versus 17.6 with CUDA graphs/5 Hz previews, both
without processing errors. Source-to-lane timestamp age stayed about 0.38 s.
On 12 archived/mirrored test inputs the graph path produced identical masks,
states and lane centers. This is compatibility evidence on those inputs, not
ground-truth accuracy or a lap-performance guarantee. SDPA attention was also
tested; its performance was inconsistent here, so it was not adopted.

Preview the controller without creating a motor publisher:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch turtlebot3_autorace_mission control_lane_adaptive.launch.py \
  dry_run:=true cruise_speed:=0.22 turn_speed:=0.12
```

Stop the preview launch and any other driving controller before starting the
driving command on a clear track:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch turtlebot3_autorace_mission control_lane_adaptive.launch.py \
  dry_run:=false cruise_speed:=0.22 turn_speed:=0.12
```

Only this explicit `dry_run:=false` launch requests motion. It waits for the
motor subscriber and sole velocity-publisher ownership. A competing publisher
causes it to release ownership and latch a stop until restarted. The node stops
on Ctrl+C. It does not forward avoidance velocity requests; `/avoid_active=true`
stops adaptive lane following. The emergency stop is latched until node restart:

```bash
ros2 topic pub --once /control/adaptive_emergency_stop std_msgs/msg/Bool '{data: true}'
```

Useful diagnostics, from sourced terminals:

```bash
ros2 topic echo /control/adaptive_lane_status
ros2 topic hz /detect/lane
ros2 run rqt_image_view rqt_image_view /dinov3/image_lane_center/compressed
```

Status reports the limiting reason and each speed bound, source age, lane FPS,
turn risk, image center error, commanded speed and fresh odometry speed when
available. Important overrides are `cruise_speed`, `turn_speed`, `kp`, `kd`,
`preview_gain`, `single_boundary_speed` (0.15), `uncertain_speed` (0.08),
`max_blind_travel` (0.08 m on turns), `straight_blind_travel` (0.12 m on confirmed
straights) and `max_travel_per_frame` (0.02 m). These bound unobserved travel. The
larger straight budget is only enabled with both boundaries, a full supported
preview and stable straight evidence; source-age and receipt watchdogs stay active.
Turn speed is a target, not a forced minimum. Clock alignment affects age limits.

For inverse direction, set `yellow_side:=right` on DINO; controller geometry and
steering conventions remain the same. To switch back, stop the adaptive launch:

```bash
ros2 launch turtlebot3_autorace_mission control_lane.launch.py
```

Validation includes unit control-envelope/timestamp tests, real ROS tests of both
preview and motor-output modes on private topics in isolated domain 173, GPU
mask/geometry parity including shape recapture, and a live controller dry-run.
No physical driving, lap time, maximum-speed or measured centering validation
was performed by the agent. Reports are under `log/autorace_tuning/adaptive_*`.

`dinov2_model` is independent of the first experiment's `dinov3_model`. It uses
the checkpoint from `Turtlebot3_part2/data/head_teacher/head.pt` by default.
The other supplied head is bundled and selected with `head_profile:=baseline`.
The checkpoint, backbone and k-means centers are local; inference needs no model download.

The backbone is `facebook/dinov2-small` (384 features, 14-pixel patches). The
trained head preserves the experiment's BatchNorm/ReLU architecture, including
the dilated convolution. Training preprocessing crops the top 40%, resizes to
width 560 with patch-aligned height, converts BGR to RGB and uses ImageNet
normalization. This preprocessing is separate from the geometry ROI.

The geometry ROI keeps the lower 45% of the camera image:
`roi_y_start: 0.55`, `roi_x_start: 0.0`, `roi_x_end: 1.0`. Predictions are mapped
back to native image coordinates before that ROI is applied. The lookahead is
0.80; a single boundary uses a 280-unit center offset. Geometry defaults to yellow
on the left and white on the right. The operator can select the inverse arrangement
with `yellow_side:=right`; there is no automatic direction switching.

The supplied k-means centers enable the experiment's cluster-4 line gate. Set
`gate_kmeans: ""` in the YAML to compare without it. Blob voting, closing and
small-component removal follow the experiment's code, with white-only refinement
described below. Temporal blending is
disabled initially to avoid adding delay. These postprocessing defaults are
explicit in `config/dinov2_model.yaml`; the weights are unchanged.

## White-mask refinement

Previously, the 3x3 patch-grid closing and blob color vote could add white cells
outside cluster gate 4 after the gate had been applied. White refinement now
requires each retained white cell to pass that gate and have a white probability
of at least 0.55 and a margin of at least 0.10 over the strongest competing class.
These are configurable starting thresholds, not calibrated accuracy guarantees.
White closing defaults to 1 (disabled); yellow keeps its previous closing size.
The white majority vote and closing cannot override those evidence checks.

Settings are `white_refine`, `white_min_probability`, `white_min_margin` and
`white_close` (an odd positive integer). They apply to both visualizations and
lane geometry. `/dinov3/status` reports the settings under `postprocessing` and
white patch counts under `latest.segmentation`. The model's patch resolution is
unchanged; native mask reconstruction is described below.

The smaller ROI changes only post-prediction geometry, not the training crop or
model input. The white thresholds can remove weak true markings, and a tighter
ROI can exclude lines on curves; inspect the masks before a supervised drive.

To restore the previous cleanup and ROI while retaining direction selection:

```bash
ros2 launch dinov2_model dinov2_model.launch.py yellow_side:=right \
  config:=/home/masters/autorace_presentation_ws/src/dinov2_model/config/previous_postprocessing.yaml
```

## Smoother native-resolution masks

`mask_interpolation: bilinear` is the new default. The node interpolates the
three neural class probability maps to the original camera crop size before
selecting a class per pixel. The cleaned patch mask limits the spatial support
for each color, interpolated cluster-4 support must be at least 0.5, and white
probability/margin checks are repeated at native resolution. Large rejected
regions cannot be filled merely by resizing. Connectivity repair below can
restore a connector backed by accepted patch-level evidence. The same native label mask drives
the debug images, binary masks, reliability estimates and lane-center geometry.

This replaces the 20-pixel staircase sampling caused by nearest-neighbor
enlargement at an 800-pixel camera width. It does not change the 14-pixel backbone
patch size, 560-pixel training input width, model weights or inference crop, and
does not create newly learned image detail. It can connect neighboring supported
predictions and smooth corners; it does not invent lines across large missing
regions. True fine-pixel accuracy still requires evaluation against labels.

The existing ROI (y 0.55, full width), gate 4 and manual left/right selection
remain in place. Compare against the previous patch masks with:

```bash
ros2 launch dinov2_model dinov2_model.launch.py yellow_side:=right mask_interpolation:=nearest
```

Run one detector at a time. The same override is available through
`config/patch_masks.yaml`. `/dinov3/status` reports `postprocessing.mask_interpolation`,
the reconstruction mode, native color-pixel counts and original patch counts
under `latest.segmentation`.

### Preserving connected lines

`preserve_mask_connectivity: true` repairs an interpolation regression: neighboring
diagonal patches can be connected in the cleaned mask but become separate islands
after score interpolation and thresholding. For each accepted patch component,
the node checks whether reconstruction split it into multiple native components.
Only split components receive a connector from a rounded half-occupancy contour
of that same component. Existing native labels of either color are preserved.

The connector remains inside interpolated gate-4 support. White patch cells must
pass the existing probability/margin checks before contributing to a connector;
the white threshold is not lowered globally. A connector can have a diluted native
score at a diagonal corner, so those specific added pixels use the accepted patch
evidence instead. Separate accepted patch components and rejected gate regions
are not joined. A region with no native line seeds is not filled.

This preserves supported mask continuity; it is not a prediction across a genuine
unobserved line. Disable the repair with `preserve_mask_connectivity: false` in
a parameter override to compare. The active setting is reported in
`postprocessing` and `latest.segmentation` on `/dinov3/status`.

## Build

This PC already has CPU Torch 2.7.0, Transformers 4.57.1 and Pillow 10.4.0 for
`/usr/bin/python3`. ROS Humble's system NumPy/OpenCV are reused. On another PC,
install matching Torch plus `requirements-hardware.txt` first.

```bash
cd /home/masters/autorace_presentation_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select dinov2_model
source install/local_setup.bash
```

## Run on this PC

Keep the physical camera, intrinsic image pipeline and robot bringup running.
Stop other lane detectors and controllers before changing perception packages.
The node publishes the same topic names as the first experiment, so only one
detector should run at a time. The launch starts perception only.

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch dinov2_model dinov2_model.launch.py \
  input_image_topic:=/camera/image_rect/compressed use_sim_time:=false
```

To select the other supplied head, add `head_profile:=baseline`. To override
settings, pass `config:=/absolute/path/to/overrides.yaml`, using node key
`/**/dinov2_model`. Restart the node to apply changed parameters.

For normal direction (yellow left, white right):

```bash
ros2 launch dinov2_model dinov2_model.launch.py yellow_side:=left
```

For inverse direction (yellow right, white left):

```bash
ros2 launch dinov2_model dinov2_model.launch.py yellow_side:=right
```

Run only one of these launches at a time. Stop the controller before restarting
perception in a different direction. This setting changes the boundary ordering
check and the direction of single-boundary offsets. The midpoint with both lines,
class IDs, 0–1000 center scale, steering convention, ROI, gate 4 and model weights
are preserved. The selected side appears in the `geometry.yellow_side` field of
`/dinov3/status`. The launch argument defaults to `left` and overrides the YAML
value. Direct `ros2 run` use can set the node parameter with `-p yellow_side:=right`.

## Topics

### CPU and GPU comparison

The workspace GPU environment is `.venv-dinov2-gpu`, using Python 3.10 and
PyTorch 2.7.0+cu128 on the RTX A4000. System Python retains PyTorch 2.7.0+cpu.
The virtual environment inherits the installed ROS, NumPy, OpenCV and
Transformers packages. No model/checkpoint, gate, ROI or controller gain changes
are required to switch devices.

Stop the driving controller first, then the existing DINO process, for a
stationary FPS comparison. Keep the camera and intrinsic calibration running.
In the DINO terminal:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch dinov2_model dinov2_model.launch.py \
  python_executable:=/home/masters/turtlebot3_ws/.venv-dinov2-gpu/bin/python \
  device:=cuda use_amp:=false
```

This starts perception only. Keep the appropriate `yellow_side:=left` or
`yellow_side:=right` for your track direction. The input remains
`/camera/image_rect/compressed`. An explicit CUDA request fails clearly if CUDA
is unavailable; it never silently claims to use the GPU while running on CPU.

The image label now shows `[cuda/fp32]` and compute FPS. For the CPU comparison,
stop DINO with Ctrl+C and rerun the same command with `device:=cpu`. Run one
DINO instance at a time on the standard output topics. Rqt uses the same topic:

```bash
ros2 run rqt_image_view rqt_image_view /dinov3/image_lane_center/compressed
ros2 topic hz /detect/lane
```

Run those in separate sourced terminals. `compute FPS` is the inverse of the
latest detector processing time: preprocessing, backbone/head, gate, mask
reconstruction and geometry. It excludes waiting for a camera frame and debug
image encoding/transport. `/detect/lane` rate measures valid control updates.
The live rate can be lower than compute capacity. `/dinov3/status` also reports
the device, GPU name, PyTorch/CUDA versions, precision and wall-clock frame rates.

### Keeping previews off the inference worker

`async_debug_images:=true` is the default. Lane/state/geometry messages are
published before a separate worker renders and encodes subscribed previews.
That worker keeps one pending frame, replacing it with newer results if busy.
Preview failures are counted separately and do not invalidate valid lane output.
The original source header is preserved on every preview.

To reduce preview overhead further, use this GPU launch:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch dinov2_model dinov2_model.launch.py \
  python_executable:=/home/masters/turtlebot3_ws/.venv-dinov2-gpu/bin/python \
  device:=cuda use_amp:=false async_debug_images:=true \
  debug_image_rate_limit:=10.0
```

The 10 Hz cap affects previews and masks only. Inference and lane output remain
uncapped. With this option, `ros2 topic hz /dinov3/image_lane_center/compressed`
will report about 10 Hz even when `/detect/lane` is faster; the compute-FPS text
inside the image still describes detector processing time. The default preview
cap is `0.0` (unlimited). For the old synchronous comparison, use
`async_debug_images:=false` with a zero cap.

The stationary November 25 live comparison with an active lane-image viewer
measured 12.02 lane updates/s synchronously versus 14.65 updates/s with
asynchronous 10 Hz previews. Both had zero inference/preview errors. This is a
short live measurement, not a guaranteed rate. Weights, gate 4, ROI and steering
gains were unchanged. No driving controller was started.

`/dinov3/status` separates `mean_decode_seconds`, `mean_inference_seconds`,
`mean_lane_publish_seconds` and `mean_debug_seconds`. With asynchronous previews,
`mean_processing_seconds` covers the inference worker only; preview work is
reported separately. `debug_replaced_frames` counts pending previews replaced
by newer results, not missing lane updates.

The comparison left one GPU perception launch running in the background. Before
starting another instance, stop that recorded launch with:

```bash
python3 /home/masters/autorace_presentation_ws/src/dinov2_model/tools/stop_gpu_preview.py
```

The helper verifies the recorded process identity before sending Ctrl+C. It
does not signal camera, bringup or controller processes. For a launch started
manually in a terminal, use Ctrl+C in that terminal.

### Checking source timestamp age

In the same comparison, source-stamp-to-lane age remained approximately 0.48 s.
Moving preview work did not resolve it. This value uses camera/PC clock stamps;
until their clocks and timestamp origin are checked, it cannot establish actual
capture-to-steering latency. It also excludes controller and motor response.

Measure the robot-to-PC clock offset without changing either clock:

```bash
python3 /home/masters/autorace_presentation_ws/src/dinov2_model/tools/check_robot_clock.py
```

Run on CO-ROBOT07 and enter the robot SSH password privately in that terminal
if prompted. The lowest-round-trip sample and its uncertainty are saved to
`log/autorace_tuning/robot_clock_check.json`. Automated SSH authentication was
unavailable during this check, so clock alignment remains unverified. No camera
timestamps, camera queues or time synchronization settings were changed.

To repeat the camera-stage measurement with the camera, calibration and DINO
running, use this read-only probe on the PC:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
python3 /home/masters/autorace_presentation_ws/src/dinov2_model/tools/measure_pipeline_latency.py
```

It measures local streams, briefly adds a remote compressed-image subscriber,
then removes that subscriber and measures recovery. The extra subscriber can
increase network traffic: the November 25 test reduced delivered camera FPS
from about 27 to 13 during that phase, recovering to about 27 afterward. Avoid
leaving extra viewers or `ros2 topic hz` subscribers on the remote camera stream
during normal operation. Use PC-local rectified/preview topics for inspection.

The report is `log/autorace_tuning/pipeline_stage_latency.json`. Same-source-frame
callback measurements found about 2.4 ms from decoded image to rectified JPEG,
and about 89 ms more to lane geometry, including frame selection, inference and
delivery to the probe. Normal source-stamp ages were already about 428 ms on the
decoded input and 521 ms at lane output. These are uncorrected timestamp ages;
the probe cannot separate robot-side capture/encoding from network delivery.
It also recorded 20 backwards source-timestamp steps in 350 normal-operation
geometry outputs. The probe reports those frames; it does not alter their handling.

### Source timestamp ordering and optional camera receiver

`reject_out_of_order_frames:=true` is now the detector default. For fresh frames
with positive source stamps, an older or repeated stamp cannot replace a newer
frame in the pending inference slot. The watermark survives taking a frame out
of that slot. `/dinov3/status` reports `out_of_order_frames`, `duplicate_frames`
and `last_accepted_source_stamp_ns`. Dropped old frames do not clear a newer valid
lane result. Invalid-age frames still use the existing freshness handling, and
a bad future timestamp cannot advance the ordering watermark.

For a stationary comparison only, `reject_out_of_order_frames:=false` restores
the previous arrival ordering. If the camera source clock is reset backward,
restart perception after correcting the clock; the watermark is not automatically
reset by old incoming packets. Source headers are never replaced with PC time.

A PC-side depth-one best-effort camera receiver was tested and rolled back:
it reduced live lane updates from 14.5 to 7.3 Hz and increased source-stamp age.
The original AutoRace intrinsic receiver was restored. The unsuccessful receiver
is archived under `backups/`, not shipped as an operational launch. The complete
comparison is `log/autorace_tuning/transport_live_ab.json`. No source JPEG quality,
resolution, calibration, model or controller settings were changed by that trial.

The restored original intrinsic launch is now managed in the background. To
stop it before starting a foreground intrinsic launch, run:

```bash
python3 /home/masters/autorace_presentation_ws/src/dinov2_model/tools/stop_gpu_preview.py --camera
```

Stop managed DINO separately with the same helper without `--camera`. For
foreground launches use Ctrl+C in their terminals. The original AutoRace camera
package is unchanged; its command remains:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 launch turtlebot3_autorace_camera intrinsic_camera_calibration.launch.py
```

Lower JPEG quality was rejected:
on 12 archived/mirrored inputs, quality 90 reduced simulated JPEG size by about
25% but changed one lane center by up to 149 units; quality 85 reduced size by
about 45% but changed one lane state. This is an offline sensitivity check, not
ground-truth accuracy evaluation. The live JPEG quality was not changed.
Details are in `log/autorace_tuning/jpeg_quality_sensitivity.json`.

A 20 FPS source-camera limit was applied and verified using the camera's dynamic
`FrameDurationLimits` control set to `[50000, 50000]` microseconds. Camera resolution
remains 800x600, JPEG quality remains 95, and calibration/model/controller settings
are unchanged. The November 25 stationary comparison against a freshly restarted
default-rate camera measured:

| Measurement | Default source rate | 20 FPS source cap |
|---|---:|---:|
| Source stamp rate on robot | 30.02 FPS | 20.01 FPS |
| Rectified image delivery on PC | 27.57 Hz | 20.01 Hz |
| Valid lane output | 14.92 Hz | 14.70 Hz |
| Mean source-to-lane timestamp age | 600 ms | 448 ms |
| Backward lane timestamps | 0 | 0 |

Estimated source JPEG payload traffic fell about 33%, excluding transport overhead.
Lane update rate stayed similar while mean timestamp age fell about 25%. The
report is `log/autorace_tuning/sourcefps_comparison.json`. These timestamp ages
retain source/clock uncertainty and do not include motor response. No driving
commands were sent. Frame duration can affect automatic exposure and motion blur,
so this short stationary test does not establish high-speed centering accuracy.
The camera control is documented by
[camera_ros](https://github.com/christianrauch/camera_ros#dynamic-frame-configuration-controls).

The PC intrinsic and GPU DINO commands are unchanged. For future camera starts,
use this command on the robot in place of its old camera command:

```bash
ros2 run camera_ros camera_node --ros-args -p format:=RGB888 \
  -p 'FrameDurationLimits:=[50000,50000]'
```

Only one camera driver should run at a time. To inspect the active control through
SSH, run this on the PC and enter the robot password privately if prompted:

```bash
bash /home/masters/autorace_presentation_ws/src/dinov2_model/tools/connect_robot_camera.sh
```

This step only inspects settings, writes a proposed override under `/tmp` on the
robot when preparing a new trial, and opens a private SSH control connection that
expires after 10 minutes. An already-applied control returns its saved and current
state without changing the running camera.
It saves the report to `log/autorace_tuning/robot_camera_transport_prepared.json`.
No rate change is made by the connection command. The robot helper's explicit
`--apply --fps 20` mode updates only the running camera's dynamic frame-duration
control, checks actual source FPS and unchanged JPEG quantization/dimensions,
and restores the original camera command on verification failure. It refuses to
apply while a driving publisher is visible. The matching `--restore` mode uses
the saved original command to reset the control, including an initially unset
default. Camera shutdown checks process identity before every signal and uses
Ctrl+C, then SIGTERM and finally SIGKILL only if the recorded camera is stuck.
The helper never publishes ROS messages or changes controller settings.
To restore the saved original camera command and its default frame timing from
the PC, with the driving controller stopped:

```bash
bash /home/masters/autorace_presentation_ws/src/dinov2_model/tools/connect_robot_camera.sh --restore
```

An initially unset, dynamically typed `FrameDurationLimits` is valid when its
descriptor advertises an Integer64 array of length two. The helper records that
state as `original_frame_duration_mode: camera_default` with null original limits,
checks the camera's supported duration range, and restores defaults through the
original camera command rather than substituting guessed previous limits.

The synchronized offline comparison on November 25 used the same teacher
checkpoint, gate 4, ROI 0.55, four CPU threads and 12 archived/mirrored inputs:

| Runtime | Detector throughput | CPU-output agreement on these inputs |
|---|---:|---|
| CPU FP32 | 4.08 FPS | Reference |
| RTX A4000 FP32 | 28.00 FPS | Identical masks, states and lane centers |
| RTX A4000 mixed precision | 30.39 FPS | Small changes; maximum center difference 3.94 units |

Default `use_amp:=false` preserves FP32. Optional `use_amp:=true` enables fp16
autocast for the backbone; the head remains FP32 and native geometry stays on CPU.
Agreement is a compatibility check, not ground-truth accuracy evaluation or a
guarantee for all live frames. This benchmark does not measure camera FPS,
network latency, motor response or high-speed centering.

Repeat the comparison without ROS publishers or motor commands:

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
/home/masters/turtlebot3_ws/.venv-dinov2-gpu/bin/python \
  /home/masters/autorace_presentation_ws/src/dinov2_model/tools/benchmark_devices.py
```

The report is `validation/cpu_cuda_comparison.json`; CPU and GPU processing are
timed on identical images with CUDA synchronization. GPU ROS tests in both track
directions exercise the real launch arguments on private topics, including
headers, source staleness, duplicate suppression and absence of motor publishers.

To recreate the environment without changing system packages:

```bash
python3 -m venv --without-pip --system-site-packages /home/masters/turtlebot3_ws/.venv-dinov2-gpu
/home/masters/turtlebot3_ws/.venv-dinov2-gpu/bin/python -m pip install --no-user \
  --cache-dir /tmp/dinov2-gpu-pip-cache \
  -r /home/masters/autorace_presentation_ws/src/dinov2_model/requirements-gpu.txt
```

The inherited system pip installs into the virtual environment prefix; the
existing CPU wheel remains outside it. The CUDA wheel/version is listed in
[PyTorch's official previous-version installation instructions](https://pytorch.org/get-started/previous-versions/).


### Output topics

Input: `/camera/image_rect/compressed`, `sensor_msgs/msg/CompressedImage`, color.

| Output | ROS type | Meaning |
|---|---|---|
| `/detect/lane` | `std_msgs/msg/Float64` | Center, full-image 0–1000, midpoint 500 |
| `/dinov3_preview/lane_state` | `std_msgs/msg/UInt8` | 0 absent, 1 yellow, 2 both, 3 white |
| `/dinov3_preview/yellow_line_reliability` | `std_msgs/msg/UInt8` | Yellow geometry coverage, 0–100 |
| `/dinov3_preview/white_line_reliability` | `std_msgs/msg/UInt8` | White geometry coverage, 0–100 |
| `/dinov3/status` | `std_msgs/msg/String` | JSON model identity, FPS, ages, errors, lane availability |
| `/dinov3/lane_geometry` | `std_msgs/msg/String` | Timestamped image-space near/far offsets and sampled centerline; no calibrated robot coordinates |
| `/dinov3/image_segmentation/compressed` | `sensor_msgs/msg/CompressedImage` | PNG segmentation and ROI border |
| `/dinov3/image_overlay/compressed` | `sensor_msgs/msg/CompressedImage` | JPEG mask/curves on the native camera view |
| `/dinov3/image_lane_center/compressed` | `sensor_msgs/msg/CompressedImage` | Same overlay, with center and lookahead marker |
| `/dinov3/yellow_mask/compressed` | `sensor_msgs/msg/CompressedImage` | Binary yellow PNG |
| `/dinov3/white_mask/compressed` | `sensor_msgs/msg/CompressedImage` | Binary white PNG |

The `/dinov3/` names are retained for compatibility; the status and image label
identify the actual DINOv2 model. Reliability measures row coverage, not model
probability. All debug images have the original camera dimensions and header.
Their publishers are always discoverable when enabled, but encoding happens
only while subscribed. No `/cmd_vel` publisher is created by this package.

```bash
source /home/masters/autorace_presentation_ws/src/dinov2_model/tools/env.sh
ros2 run rqt_image_view rqt_image_view /dinov3/image_lane_center/compressed
```

`LOOKAHEAD ERROR` is the controller's `center - 500` at row 0.80, in image units
and native pixels. White marks target 500, green marks the detected center, and
the orange arrow joins them. On a bend this point can move sideways even when
the robot is centered nearer the camera; zero lookahead error is not a physical
cross-track guarantee.

`NEAR IMAGE OFFSET` uses supported centerline points at row 0.94 (magenta marker),
with the image offset also expressed as a fraction of the visible lane width
when both boundaries support it. Positive means lane center right of the image
target, negative means left. There is no extrapolation to fill missing near-row
evidence. A single-boundary estimate does not supply a measured lane width.
These are uncalibrated camera-image proxies, not robot offset in metres.
Camera alignment and a physically centered reference still need validation.

`/dinov3/lane_geometry` adds source stamp/frame ID, native dimensions, validity,
the same lookahead error, near/far samples and a sampled centerline. Invalid,
stale or duplicate-publisher frames are marked unusable. The existing
`/detect/lane` value, ROI, masks, model weights and fitting logic are unchanged.
Restart the existing DINO process after updating; keep only one detector running.

For status and output rate:

```bash
ros2 topic echo /dinov3/status
ros2 topic hz /detect/lane
```

Run those checks in separate terminals, sourcing the same environment.

The original AutoRace control launch can consume `/detect/lane` directly:

```bash
ros2 launch turtlebot3_autorace_mission control_lane.launch.py
```

That command can move the robot immediately. Start it only for a supervised
test after checking perception. The stock controller does not stop merely
because DINO stopped publishing. Stop the controller before stopping perception.
This package's verification does not perform a driving test.

## Verification and provenance

`test/` covers head compatibility, training preprocessing, ROI mapping, center
units, image transport and the perception-only launch. The opt-in ROS test uses
an isolated domain and remaps every output to a unique test prefix.
`validation/` holds build/test evidence and example renders from a previously
recorded camera frame. These are software checks; ground-truth accuracy
evaluation is deferred.

Run the unit tests after building and sourcing the workspace:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest src/dinov2_model/test -q
```

The ROS integration test is skipped by default. To run it locally without
connecting to the robot domain:

```bash
ROS_DOMAIN_ID=173 ROS_LOCALHOST_ONLY=1 DINOV2_ROS_TESTS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest src/dinov2_model/test/test_ros_integration.py -q
```

Weights and source copies have SHA256 records in `models/provenance.json`.
The original training folders and the first experiment are not modified.
See `NOTICE`, `LICENSE-MIT`, `LICENSE-APACHE`, and the bundled backbone model card.


### December 1 latency checks

See `../../../docs/latency.html` and run `bash /home/masters/autorace_presentation_ws/scripts/check_latency.sh --seconds 20` with camera and DINO on. No controller is started. Working compressed input is retained; the raw-image shortcut was rejected after input sensitivity checks.

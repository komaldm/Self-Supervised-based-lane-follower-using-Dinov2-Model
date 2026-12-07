# AutoRace speed profiles

The default `control_lane.launch.py` keeps the original AutoRace behavior.
`speed_profile:=improved` is the earlier straight-only boost. The new opt-in
`speed_profile:=fast` raises the turn target as well and scales steering with
forward speed. Fast mode now uses filtered derivative damping and a fixed
steering speed reference to address weaving. The second-experiment DINO overlay
shows the signed lane-center error; its model and geometry are unchanged.
`dinov3_model` and `dinov2_control` remain unchanged.

## Build and run

```bash
cd /home/masters/turtlebot3_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select turtlebot3_autorace_mission
```

In the controller terminal, source the existing hardware environment:

```bash
source /home/masters/turtlebot3_ws/src/dinov2_model/tools/env.sh
```

Stop the current controller first. Keep camera, intrinsic processing, one DINO
and robot bringup running. Run only one driving controller. This command can
move the robot and needs a supervised clear-track trial:

```bash
ros2 launch turtlebot3_autorace_mission control_lane.launch.py \
  speed_profile:=fast cruise_speed:=0.12 turn_speed:=0.10
```

After a successful track comparison, a higher pair for another trial is:

```bash
ros2 launch turtlebot3_autorace_mission control_lane.launch.py \
  speed_profile:=fast cruise_speed:=0.14 turn_speed:=0.10
```

Stop each run with Ctrl+C before switching. To restore the original profile:

```bash
ros2 launch turtlebot3_autorace_mission control_lane.launch.py
```

The original profile is preserved for valid lane inputs. Both optional profiles
stop on invalid centers and on a one-second lane receipt timeout. Both send
repeated zero commands on shutdown while the ROS context is still active.
No test moves the robot. The controller does not enforce exclusive motor-topic
ownership; stop other publishers, including `dinov2_control`, before use.

## Why cruise speed did not improve turns before

Original AutoRace uses
`min(MAX_VEL * max(1 - abs(error)/500, 0)^2.2, 0.05)`.
The earlier improved profile only raised that cap for errors below 100.
Increasing `cruise_speed` left the turn curve unchanged: approximately 0.0325 m/s
at error 200 and 0.0133 at 300, using the default curve coefficient 0.1.

Fast mode uses a different speed target:

- Between errors 0 and 200, interpolate from `cruise_speed` to `turn_speed`.
- Between errors 200 and 300, request `turn_speed`.
- From error 300 to 500, taper the target toward zero.
- Apply the external speed limit and the coupled wheel/angular command limits.

`turn_speed` is a target, not a forced minimum. Large errors, wheel constraints,
starts, missing/invalid lane data or a zero external limit may reduce output.
With default 0.12/0.10 settings, steady command examples (zero derivative) are:

| Absolute error | Original speed (m/s) | Fast raw target (m/s) | Fast constrained command (m/s) |
|---|---:|---:|---:|
| 0 | 0.050 | 0.120 | 0.120 |
| 100 | 0.050 | 0.110 | 0.110 |
| 200 | 0.0325 | 0.100 | 0.100 |
| 300 | 0.0133 | 0.100 | 0.100 |

These are commands, not measured hardware velocities. The faster turn mode is
not a constant forward-speed controller. It keeps recovery slowdown and supports
separate straight/turn speed requests.

## Steering and limits

Original and improved profiles retain center 500, Kp 0.001, Kd 0 and their
original steering output. Fast mode uses
`yaw = -(kp * error + clamp(kd * filtered_error_rate, +/-max_damping))`
and multiplies that by commanded forward speed / `steering_reference_speed`.
The reference is fixed at 0.05 m/s. The earlier fast implementation divided by
the old error-dependent speed curve, greatly increasing gain at large errors;
that denominator is removed. This revision intentionally changes fast steering.

The derivative uses elapsed time between new lane samples, not the 20 Hz motor
timer. A 0.20-second low-pass filter and 0.15 rad/s contribution cap limit noise.
When the robot returns toward center, the derivative opposes the P correction,
reducing overshoot; when moving away, it strengthens correction. It resets on
invalid/stale input and avoidance transitions. `kd:=0.0` selects P-only fast
control. This Kd is in per-second units, unlike the old AutoRace per-frame Kd.
No temporal filter is added to the center measurement itself, and no integral
bias or camera-center shift is introduced. These are initial test gains, not
hardware-validated centering guarantees.

Fast commands must fit `abs(v +/- wheel_separation * yaw / 2) <= max_wheel_speed`
and `abs(yaw) <= max_angular`. If either would be exceeded, reduce both forward
and angular commands by the same factor to preserve their ratio. Feed that
reduction back into the acceleration ramp, preventing a stored excess speed
from jumping out when the turn ends.

Default separation 0.160 m matches the workspace Burger configuration.
`max_wheel_speed=0.20` m/s is a software command envelope, not a measured motor
limit. `max_angular=2.0` rad/s uses the original AutoRace angular clamp. These
bounds do not establish the maximum reliable speed on this track. Physical
speed, braking, camera latency and segmentation must be checked on hardware.
This controller does not anticipate lane heading/curvature ahead of its scalar
center observation or add obstacle avoidance.

## Settings and status

| Argument | Fast default | Earlier improved default |
|---|---:|---:|
| `cruise_speed` | 0.12 m/s | 0.06 m/s |
| `turn_speed` | 0.10 m/s | unused |
| `acceleration` | 0.12 m/s^2 | 0.03 m/s^2 |
| `lane_timeout` | 1.0 s | 1.0 s |
| `max_angular` | 2.0 rad/s | unused |
| `max_wheel_speed` | 0.20 m/s | unused |
| `wheel_separation` | 0.160 m | unused |
| `straight_error_limit` | unused | 100 |
| `kp` | 0.001 | unused |
| `kd` | 0.0003 | unused |
| `derivative_filter` | 0.20 s | unused |
| `max_damping` | 0.15 rad/s before speed scaling | unused |
| `steering_reference_speed` | 0.05 m/s | unused |

Fast mode requires `0 < turn_speed <= cruise_speed <= 0.20`. This configurable
upper bound is not a validated track-speed maximum. Settings apply at startup;
restart to change them. No gain/timeout changes are needed to select a speed pair.
Fast mode accelerates from rest to 0.12 in about one second if inputs stay valid.
Slowdown commands take effect immediately; physical braking takes time.

For original/improved, `/control/max_vel` retains its old curve-coefficient
meaning and starts at 0.1. In fast mode it is a hard forward speed cap, initially
set to `cruise_speed`, so requesting 0.12 does not hit a hidden 0.1 cap. A publisher
on `/control/max_vel` can still lower this cap. Zero stops both fast command
components. Negative/nonfinite limits are ignored. Limit updates do not refresh
the lane watchdog.

Fast mode publishes command diagnostics at 2 Hz:

```bash
ros2 topic echo /control/lane_status
```

Fields include profile, requested straight/turn speeds, external `speed_limit`,
raw `target_speed`, `commanded_speed`, `angular_command`, command-limit flag,
center error, lane receipt age, P/D terms and stop/limit reason. `measured_speed`
comes from `/odom`, separately from `commanded_speed`. Odometry with a missing,
future or old source stamp, or silent for more than 0.5 seconds, is reported as
null. Odometry is optional telemetry, not a new motion gate. Stale/invalid lanes stop both command
components; valid recovery starts a new ramp. The watchdog uses message receipt
time because `/detect/lane` has no camera timestamp. It does not verify image
age or confidence.

Optional profiles publish at 20 Hz and immediately on new lane input, retaining
the last steering between frames. This does not improve the perception rate.
Avoidance forwarding remains unchanged: optional lane output pauses while
`/avoid_active` is true, then waits for a new lane and restarts its ramp on return.
Repeated false avoidance messages do not restart the ramp.

## rqt center-error view

Restart the existing `dinov2_model` process to load the updated renderer. Keep
one detector running, using the same `yellow_side` as your track direction.

```bash
ros2 run rqt_image_view rqt_image_view /dinov3/image_lane_center/compressed
```

The white reference is the controller target at 500, the green marker is the
detected center, and the orange arrow joins them at the control lookahead row.
`LOOKAHEAD ERROR = center - 500` is shown in image units and native pixels.
On bends this can be nonzero with a centered near-field lane. `NEAR IMAGE OFFSET`
separately samples row 0.94 and, when both boundaries are observed, expresses
offset relative to visible lane width. The magenta marker identifies that row.
Positive means lane center right of the image target; negative means left.
Both are image proxies, not calibrated physical robot cross-track offsets.
Missing geometry is unavailable rather than zero. No control gain is changed
by adding these measurements.
The same annotation is on `/dinov3/image_overlay/compressed`; masks and
segmentation predictions are unchanged. Archived-frame preview:
`src/dinov2_model/validation/center_error_overlay.png`.

## Record centering before changing more gains

Stop the controller before restarting updated DINO to load the geometry topic
and new overlay. Keep one detector and one driving controller. Use a known
working baseline for comparison. A stationary, physically centered, straight
reference is needed to check camera alignment; the near image target is not
automatically a calibrated robot-center target.

During the next supervised lap, in an extra sourced terminal:

```bash
ros2 run turtlebot3_autorace_mission centering_audit --duration 45
```

This command only subscribes: it does not start perception, control or motion.
It records timestamped geometry, controller status, `/cmd_vel`, `/odom`, and
up to two overlay images per second. Outputs go beneath
`$ROS_LOG_DIR/centering_audit/<timestamp>/`: `samples.jsonl`, `images/`, and
`summary.json`. The image source stamps align with geometry source stamps.
Image subscriptions activate the existing lazy image rendering, as rqt does.

The summary reports separate lookahead/near error distributions, relative lane
offset, source age, valid-frame rate, single-boundary frames, and commanded vs
measured velocity sample statistics. These are not time-weighted lap averages
or calibrated physical accuracy results. No valid geometry is reported as
missing data, not perfect tracking. Near-row gaps and single-boundary estimates
remain explicit rather than being hidden or assigned a zero error.

The current scalar PD controller reacts to one image row and does not separately
model path heading or calibrated curvature. A small or zero error at that row
alone cannot establish centered physical tracking throughout a bend. Successful
software checks do not establish a validated fast track speed. Review the
recorded geometry, latency and actual drift before selecting further gains or
implementing anticipatory path control.

## Verification and backup

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
  src/turtlebot3_autorace/turtlebot3_autorace_mission/test/test_lane_speed.py -q

ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1 AUTORACE_SPEED_ROS_TESTS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
  src/turtlebot3_autorace/turtlebot3_autorace_mission/test/test_speed_ros.py -q
```

ROS tests use unique private topics, synthetic lane data and isolated domain
174. They never publish to the robot. Results are in `validation/`.
Pre-change copies are under `backups/autorace_before_fast_turns_*` and
`backups/autorace_before_speed_profiles_*` in the workspace.

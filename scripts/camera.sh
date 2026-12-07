#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec ros2 launch turtlebot3_autorace_camera intrinsic_camera_calibration.launch.py "$@"

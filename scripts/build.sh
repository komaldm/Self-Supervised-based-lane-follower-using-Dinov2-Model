#!/usr/bin/env bash
set -eo pipefail
DINO_BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
cd "$DINO_BUILD_ROOT"
colcon build --symlink-install --base-paths src --packages-select dinov2_model turtlebot3_autorace_camera turtlebot3_autorace_mission

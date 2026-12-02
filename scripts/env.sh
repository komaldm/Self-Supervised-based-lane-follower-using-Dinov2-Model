#!/usr/bin/env bash
DINO_WORKSPACE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
if [[ -f "$DINO_WORKSPACE_ROOT/install/local_setup.bash" ]]; then
  source "$DINO_WORKSPACE_ROOT/install/local_setup.bash"
fi
source "$DINO_WORKSPACE_ROOT/config/runtime.env"
export DINO_WORKSPACE_ROOT DINO_PYTHON
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_LOG_DIR="$DINO_WORKSPACE_ROOT/log/ros"

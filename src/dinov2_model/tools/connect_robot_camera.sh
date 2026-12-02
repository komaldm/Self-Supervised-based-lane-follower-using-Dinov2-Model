#!/usr/bin/env bash
# Authenticate privately; inspect settings by default, or explicitly restore.
set -euo pipefail
TASK_ACTION="inspect"
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 1 || "$1" != "--restore" ]]; then
    echo "Usage: bash connect_robot_camera.sh [--restore]" >&2
    exit 2
  fi
  TASK_ACTION="restore"
fi
TASK_TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_SSH_DIR="/tmp/dinov2-camera-ssh-$(id -u)"
if [[ -L "$TASK_SSH_DIR" || ( -e "$TASK_SSH_DIR" && ( ! -d "$TASK_SSH_DIR" || ! -O "$TASK_SSH_DIR" ) ) ]]; then
  echo "Unexpected SSH socket directory ownership; refusing to continue." >&2
  exit 1
fi
mkdir -p -- "$TASK_SSH_DIR"
chmod 700 -- "$TASK_SSH_DIR"
if [[ "$TASK_ACTION" == "restore" ]]; then
  echo 'This will restore the original camera command and frame timing.'
else
  echo 'This step inspects camera settings without changing the running camera.'
fi
echo 'Enter the robot SSH password only here if prompted.'
echo 'The authenticated SSH connection remains available for this task for 10 minutes.'
TASK_REPORT="$TASK_TOOLS_DIR/../../../log/autorace_tuning/robot_camera_transport_prepared.json"
TASK_REMOTE_COMMAND='source /opt/ros/humble/setup.bash && source /home/ubuntu/turtlebot3_ws/install/setup.bash && ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp python3 -'
if [[ "$TASK_ACTION" == "restore" ]]; then
  TASK_REMOTE_COMMAND+=' --restore'
  TASK_REPORT="$TASK_TOOLS_DIR/../../../log/autorace_tuning/robot_camera_transport_restore.json"
fi
mkdir -p -- "$(dirname -- "$TASK_REPORT")"
ssh -o ControlMaster=auto -o ControlPersist=600 -o ControlPath="$TASK_SSH_DIR/control" \
  -o StrictHostKeyChecking=yes -o ConnectTimeout=5 ubuntu@192.168.0.200 \
  "$TASK_REMOTE_COMMAND" \
  < "$TASK_TOOLS_DIR/robot_camera_transport.py" > "$TASK_REPORT.tmp"
mv -- "$TASK_REPORT.tmp" "$TASK_REPORT"
cat -- "$TASK_REPORT"
if [[ "$TASK_ACTION" == "restore" ]]; then
  echo 'Original camera command and frame timing restored.'
else
  echo 'Camera settings inspected. Tell Codex the connection is ready.'
fi

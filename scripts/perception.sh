#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ ! -x "$DINO_PYTHON" ]]; then
  echo "Set DINO_PYTHON to a compatible environment; see DINO_WORKSPACE.txt." >&2
  exit 1
fi
exec ros2 launch dinov2_model dinov2_model.launch.py   python_executable:="$DINO_PYTHON" input_image_topic:=/camera/image_rect/compressed   device:=auto use_amp:=false use_cuda_graph:=false debug_image_rate_limit:=5.0 "$@"

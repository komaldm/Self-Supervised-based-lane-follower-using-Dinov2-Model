#!/usr/bin/env bash
set -eo pipefail
DINO_BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
cd "$DINO_BUILD_ROOT"
colcon build --symlink-install --base-paths src --packages-select dinov2_model

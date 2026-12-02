#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec ros2 run rqt_image_view rqt_image_view /dinov3/image_presentation/compressed "$@"

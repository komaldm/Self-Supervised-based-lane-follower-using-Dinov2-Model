#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec python3 "$DINO_WORKSPACE_ROOT/src/dinov2_model/tools/record_presentation.py" "$@"

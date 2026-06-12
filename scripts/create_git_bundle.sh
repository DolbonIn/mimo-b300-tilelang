#!/usr/bin/env bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
git bundle create ../mimo-b300-tilelang.bundle --all
cd ..
zip -r mimo-b300-tilelang-project.zip mimo-b300-tilelang -x 'mimo-b300-tilelang/.venv/*' 'mimo-b300-tilelang/__pycache__/*'
echo "created ../mimo-b300-tilelang.bundle and ../mimo-b300-tilelang-project.zip"

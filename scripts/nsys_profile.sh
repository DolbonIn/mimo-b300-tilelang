#!/usr/bin/env bash
set -euo pipefail
NAME=${1:-baseline}
shift || true
mkdir -p runs/artifacts/${NAME}
if [ "$#" -eq 0 ]; then
  COMMAND=(python scripts/list_experiments.py)
else
  COMMAND=("$@")
fi
nsys profile \
  -t cuda,nvtx,nvlink,osrt,cudnn,cublas,nccl \
  --cuda-memory-usage=true \
  --gpu-metrics-device=all \
  --force-overwrite=true \
  -o "runs/artifacts/${NAME}/nsys_${NAME}" \
  "${COMMAND[@]}"

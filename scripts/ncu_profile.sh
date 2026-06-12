#!/usr/bin/env bash
set -euo pipefail
NAME=${1:-mxfp4_moe}
shift || true
mkdir -p runs/artifacts/${NAME}
if [ "$#" -eq 0 ]; then
  COMMAND=(python scripts/list_experiments.py)
else
  COMMAND=("$@")
fi
ncu \
  --target-processes all \
  --kernel-name-base demangled \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --section WarpStateStats \
  --section LaunchStats \
  -o "runs/artifacts/${NAME}/ncu_${NAME}" \
  "${COMMAND[@]}"

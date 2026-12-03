#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/wetveg2mm results/wetveg_karanj
exec 8>data/wetveg2mm/pipeline.lock
flock -n 8 || exit 0
echo "$$" > data/wetveg2mm/pipeline.pid
trap 's=$?; printf "%s pipeline exit %s\n" "$(date -Is)" "$s"; exit "$s"' EXIT
echo "$(date -Is) Waiting for the verified WetVeg download"
# The downloader releases its lock when verified or after an exhausted retry.
flock data/wetveg2mm/download.lock true
if [[ ! -f data/wetveg2mm/WetVeg-2mm.zip ]]; then
    bash data/wetveg2mm/download.sh
fi
[[ -f data/wetveg2mm/WetVeg-2mm.zip ]]
echo "$(date -Is) Starting polygon audit and Indian development comparison"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -u -m src.tree_classifier.wetveg_pilot

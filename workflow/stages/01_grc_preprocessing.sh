#!/bin/bash

set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"

echo "=== GRC preprocessing ==="
echo "Start: $(date)"
echo "Host: $(hostname)"
echo "Repo: $REPO_ROOT"


"$HYTEST_PYTHON" src/preprocessing/huc6_download.py
"$HYTEST_PYTHON" scripts/download_conus404_regions.py


"$GRC_PYTHON" src/preprocessing/coarsen_conus404_to_8km.py all --engine h5netcdf
"$GRC_PYTHON" scripts/calculate_spei_training_data.py \
    --regions san_joaquin rio_grande_elephant_butte smoky_hill puget_sound white_yampa \
    --base-dir "$DATA_ROOT/regions" \
    --timescale 13 \
    --n-jobs 32
"$GRC_PYTHON" scripts/concat_teleconnections.py

echo "Finished: $(date)"

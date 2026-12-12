#!/bin/bash

set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"

REGIONS=(san_joaquin rio_grande_elephant_butte smoky_hill puget_sound white_yampa)

echo "=== Persistence baselines ==="
echo "Start: $(date)"
for REGION in "${REGIONS[@]}"; do
    "$GRC_PYTHON" scripts/run_persistence_model.py --mode generic-all-seasons --region "$REGION" --varname SPEI3 --max-lag 13 --buffer-days 14 --min-samples 10 --start-year 1980 --end-year 2024 --persistence-type damped --out-dir results/persistence_baselines/damped
    "$GRC_PYTHON" scripts/run_persistence_model.py --mode generic-all-seasons --region "$REGION" --varname SPEI3 --max-lag 13 --buffer-days 14 --min-samples 10 --start-year 1980 --end-year 2024 --persistence-type raw --out-dir results/persistence_baselines/raw
done

echo "Finished: $(date)"

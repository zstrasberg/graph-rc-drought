#!/bin/bash

set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"


echo "=== ReservoirPy winning-model forecasts ==="
echo "Start: $(date)"
"$GRC_PYTHON" scripts/run_seasonal_forecasts_reservoirpy_baseline.py --regions san_joaquin rio_grande_elephant_butte smoky_hill puget_sound white_yampa --optuna-dir src/configs/reservoirpy --config src/configs/grc_forecast_config_clim_anom.yaml --output-root "$FINAL_ESN_FORECAST_ROOT" --chunk-nodes 256

echo "Finished: $(date)"

#!/bin/bash

set -euo pipefail

SMOKE_STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SMOKE_STAGE_DIR/../../common_paths.sh"
STAGE_SMOKE_ROOT="$SMOKE_ROOT/reservoirpy"
export STAGE_SMOKE_ROOT

cd "$REPO_ROOT"


mkdir -p "$STAGE_SMOKE_ROOT"

echo "=== ReservoirPy computational smoke test ==="
echo "Region: san_joaquin"
echo "Dates: 1"
echo "Seeds: 1"
echo "Output: $STAGE_SMOKE_ROOT"
echo "Start: $(date)"

"$GRC_PYTHON" scripts/run_seasonal_forecasts_reservoirpy_baseline.py \
    --regions san_joaquin \
    --optuna-dir src/configs/reservoirpy \
    --config src/configs/grc_forecast_config_clim_anom.yaml \
    --output-root "$STAGE_SMOKE_ROOT" \
    --chunk-nodes 256 \
    --max-dates 1 \
    --max-seeds 1

echo "Finished: $(date)"

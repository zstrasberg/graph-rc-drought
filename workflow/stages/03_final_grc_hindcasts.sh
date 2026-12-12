#!/bin/bash
set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"

select_regions "$@"

for REGION in "${SELECTED_REGIONS[@]}"; do
    export REGION

    echo "=== Final GRC hindcasts ==="
    echo "Region: $REGION"
    echo "Forecast root: $FINAL_GRC_FORECAST_ROOT"
    echo "Seeds: 0 1 2 3 4"
    echo "Mode: missing-only"
    echo "Start: $(date)"

    "$GRC_PYTHON" - <<'PYCODE'
import os
from src.forecasting.seasonal_forecast_runner_clim_anom import run

run(
    regions=[os.environ["REGION"]],
    start_year=2000,
    end_year=2024,
    save_root=os.environ["FINAL_GRC_FORECAST_ROOT"],
    seeds=list(range(5)),
    yaml_path="src/configs/grc_forecast_config_clim_anom.yaml",
    n_jobs=32,
    mode="missing-only",
)
PYCODE

    echo "Finished region $REGION: $(date)"
done

#!/bin/bash

set -euo pipefail

SMOKE_STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SMOKE_STAGE_DIR/../../common_paths.sh"
STAGE_SMOKE_ROOT="$SMOKE_ROOT/grc"
export STAGE_SMOKE_ROOT

cd "$REPO_ROOT"


mkdir -p "$STAGE_SMOKE_ROOT"

# Make a temporary copy of the real paper config, changing ONLY the
# requested forecast starts so this test runs one window instead of four.
"$GRC_PYTHON" - <<'PY'
from pathlib import Path
import os
import yaml

src = Path("src/configs/grc_forecast_config_clim_anom.yaml")
dst = Path(os.environ["STAGE_SMOKE_ROOT"]) / "smoke_config.yaml"

cfg = yaml.safe_load(src.read_text())
cfg["constants"]["forecast_start_month_days"] = ["07-01"]

dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Smoke config written to {dst}")
PY

echo "=== GRC computational smoke test ==="
echo "Region: san_joaquin"
echo "Year: 2024"
echo "Seed: 0"
echo "Expected windows: 1"
echo "Output: $STAGE_SMOKE_ROOT"
echo "Start: $(date)"

"$GRC_PYTHON" - <<'PY'
from pathlib import Path
import os
from src.forecasting.seasonal_forecast_runner_clim_anom import run

run(
    regions=["san_joaquin"],
    start_year=2024,
    end_year=2024,
    save_root=os.environ["STAGE_SMOKE_ROOT"],
    seeds=[0],
    yaml_path=str(Path(os.environ["STAGE_SMOKE_ROOT"]) / "smoke_config.yaml"),
    n_jobs=1,
    mode="all",
)
PY

echo "Finished: $(date)"

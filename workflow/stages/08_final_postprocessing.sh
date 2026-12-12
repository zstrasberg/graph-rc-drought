#!/bin/bash

set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
FORECAST_ROOT="$FINAL_GRC_FORECAST_ROOT"
ESN_ROOT="$FINAL_ESN_FORECAST_ROOT"
if [[ -d "$RESULTS_ROOT/persistence_baselines/damped" ]]; then
    DP_ROOT="$RESULTS_ROOT/persistence_baselines/damped"
else
    DP_ROOT="$REFERENCE_RESULTS_ROOT/persistence_baselines/damped"
fi

cd "$REPO_ROOT"


# ----------------------------------------------------------------------
# CHECK-ONLY MODE
#
# This validates Python syntax and CLI interfaces without recalculating
# any scientific outputs.
#
# Recommended quick test:
#   sbatch --export=ALL,POSTPROCESS_CHECK_ONLY=YES \
#     workflow/slurm/08_final_postprocessing.sbatch
# ----------------------------------------------------------------------
if [[ "${POSTPROCESS_CHECK_ONLY:-NO}" == "YES" ]]; then
    echo "=== Postprocessing CHECK-ONLY MODE ==="

    "$GRC_PYTHON" -m py_compile \
        scripts/calculate_ensemble_errors.py \
        scripts/calculate_gridcell_paired_errors.py \
        scripts/calculate_directional_hit_rate.py \
        scripts/calculate_murphy_decomposition.py \
        scripts/table3_create_grc_reservoirpy_comparison.py

    "$GRC_PYTHON" scripts/calculate_gridcell_paired_errors.py --help >/dev/null
    "$GRC_PYTHON" scripts/calculate_directional_hit_rate.py --help >/dev/null
    "$GRC_PYTHON" scripts/calculate_murphy_decomposition.py --help >/dev/null
    "$GRC_PYTHON" scripts/table3_create_grc_reservoirpy_comparison.py --help >/dev/null

    echo "CHECK-ONLY MODE passed."
    exit 0
fi

# Set FORCE_GRIDCELL_REBUILD=YES only if you specifically want to rebuild
# the already-validated Figure 4 paired-error NetCDFs. Otherwise existing
# files are safely reused/skipped by the producer.
GRIDCELL_OVERWRITE_ARGS=()
if [[ "${FORCE_GRIDCELL_REBUILD:-NO}" == "YES" ]]; then
    GRIDCELL_OVERWRITE_ARGS+=(--overwrite)
fi

echo "=== Final paper postprocessing ==="
echo "Forecast root: $FORECAST_ROOT"
echo "DP root:       $DP_ROOT"
echo "ESN root:      $ESN_ROOT"
echo "Start:         $(date)"

echo
echo "=== 1. Ensemble means and error summaries ==="
"$GRC_PYTHON" scripts/calculate_ensemble_errors.py

echo
echo "=== 2. Grid-cell paired squared errors for Figure 4 ==="
"$GRC_PYTHON" scripts/calculate_gridcell_paired_errors.py \
    --forecast-root "$FORECAST_ROOT" \
    --dp-root "$DP_ROOT" \
    --output-dir "$RESULTS_ROOT/gridcell_significance" \
    "${GRIDCELL_OVERWRITE_ARGS[@]}"

echo
echo "=== 3. Binary directional skill for Figure 7 ==="
"$GRC_PYTHON" scripts/calculate_directional_hit_rate.py \
    --forecast-root "$FORECAST_ROOT" \
    --data-root "$DATA_ROOT/regions" \
    --n-lags 13 \
    --dp-buffer-days 14 \
    --dp-min-samples 10

echo
echo "=== 4. Murphy decomposition ==="
"$GRC_PYTHON" scripts/calculate_murphy_decomposition.py \
    --forecast-root "$FORECAST_ROOT" \
    --output-dir "$RESULTS_ROOT/murphy_decomposition"

echo
echo "=== 5. Table 3: GRC vs ReservoirPy vs damped persistence ==="
"$GRC_PYTHON" scripts/table3_create_grc_reservoirpy_comparison.py \
    --esn-root "$ESN_ROOT" \
    --grc-root "$FORECAST_ROOT" \
    --dp-root "$DP_ROOT" \
    --output-dir "$RESULTS_ROOT/reservoirpy_baseline/table3"

echo
echo "Finished: $(date)"

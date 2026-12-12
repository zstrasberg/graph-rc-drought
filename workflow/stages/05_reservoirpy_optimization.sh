#!/bin/bash

set -euo pipefail

# ----------------------------------------------------------------------
# SAFETY: This is the full, expensive ReservoirPy hyperparameter search.
# It must be explicitly enabled at submission time.
# ----------------------------------------------------------------------
if [[ "${RUN_FULL_ESN_OPT:-NO}" != "YES" ]]; then
    echo "Refusing to run full ReservoirPy hyperparameter optimization."
    echo
    echo "To run intentionally, submit with:"
    echo "  RUN_FULL_ESN_OPT=YES ESN_HPARAM_RUN_TAG=<unique_tag> bash workflow/stages/05_reservoirpy_optimization.sh [region ...]"
    exit 2
fi

: "${ESN_HPARAM_RUN_TAG:?ESN_HPARAM_RUN_TAG must be set to a unique run name}"

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"


select_regions "$@"


for REGION in "${SELECTED_REGIONS[@]}"; do
    # Each tagged reproduction run gets its own Optuna directory.
    # The study names themselves remain canonical so the downstream
    # best-forecast runner can read the resulting *_best.json files.
    OUTPUT_DIR="$RESULTS_ROOT/reservoirpy_baseline/optuna_reproduction_runs/${ESN_HPARAM_RUN_TAG}"
    STUDY_NAME="esn_${REGION}_12dates_5seeds"

    mkdir -p "$OUTPUT_DIR"

    DATABASE_PATH="${OUTPUT_DIR}/${STUDY_NAME}.sqlite3"
    BEST_JSON_PATH="${OUTPUT_DIR}/${STUDY_NAME}_best.json"

    # Never silently resume or append trials to an existing study.
    if [[ -e "$DATABASE_PATH" || -e "$BEST_JSON_PATH" ]]; then
        echo "Refusing to reuse an existing ReservoirPy study for region: $REGION"
        echo "Existing study files detected in:"
        echo "  $OUTPUT_DIR"
        echo "Choose a new ESN_HPARAM_RUN_TAG."
        exit 2
    fi

    echo "=== ReservoirPy ESN optimization ==="
    echo "Region:     $REGION"
    echo "Run tag:    $ESN_HPARAM_RUN_TAG"
    echo "Output dir: $OUTPUT_DIR"
    echo "Study:      $STUDY_NAME"
    echo "Start:      $(date)"

    "$GRC_PYTHON" scripts/optimize_reservoirpy.py \
        --region "$REGION" \
        --periods-csv src/configs/hparam_opt_periods_3mo.csv \
        --config src/configs/grc_forecast_config_clim_anom.yaml \
        --output-dir "$OUTPUT_DIR" \
        --study-name "$STUDY_NAME" \
        --n-trials 100 \
        --seeds 5,6,7,8,9 \
        --ridge-n-sample-nodes 125 \
        --ridge-sample-seed 0 \
        --chunk-nodes 256 \
        --cache-datasets 1

    echo "Finished: $(date)"
done

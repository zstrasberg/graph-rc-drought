#!/bin/bash

set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"


select_regions "$@"

for REGION in "${SELECTED_REGIONS[@]}"; do
    OUTPUT_DIR="$RESULTS_ROOT/feature_combo_results_clim_anom_final/by_region/${REGION}"

    # ----------------------------------------------------------------------
    # TEST MODE
    #
    # This checks that the current Python file compiles and that its CLI is
    # available, but deliberately does NOT launch the expensive experiment.
    #
    # Recommended test submission:
    #   FEATURE_COMBO_TEST_MODE=YES bash workflow/stages/07_feature_combo_experiments.sh san_joaquin
    # ----------------------------------------------------------------------
    if [[ "${FEATURE_COMBO_TEST_MODE:-NO}" == "YES" ]]; then
        echo "=== Feature-combination TEST MODE ==="
        echo "Region selected: $REGION"
        echo "No model experiment will be run."

        "$GRC_PYTHON" -m py_compile scripts/run_feature_combos_clim_anom.py
        "$GRC_PYTHON" scripts/run_feature_combos_clim_anom.py --help

        echo "TEST MODE passed."
        exit 0
    fi

    # ----------------------------------------------------------------------
    # SAFETY: full feature-combination experiment is expensive and must be
    # explicitly enabled.
    # ----------------------------------------------------------------------
    if [[ "${RUN_FULL_FEATURE_COMBOS:-NO}" != "YES" ]]; then
        echo "Refusing to run full feature-combination experiment."
        echo
        echo "For a safe interface test:"
        echo "  FEATURE_COMBO_TEST_MODE=YES bash workflow/stages/07_feature_combo_experiments.sh san_joaquin"
        echo
        echo "To run the full five-region experiment intentionally:"
        echo "  RUN_FULL_FEATURE_COMBOS=YES bash workflow/stages/07_feature_combo_experiments.sh"
        exit 2
    fi

    # Do not silently overwrite an already completed regional result.
    if [[ -e "${OUTPUT_DIR}/feature_combo_target_nrmse_detail.csv" ]]; then
        echo "Refusing to overwrite existing feature-combination results:"
        echo "  ${OUTPUT_DIR}/feature_combo_target_nrmse_detail.csv"
        echo "Move/remove that regional output directory first if you intentionally want to rerun it."
        exit 2
    fi

    echo "=== Feature-combination experiment ==="
    echo "Region:     $REGION"
    echo "Output dir: $OUTPUT_DIR"
    echo "Start:      $(date)"

    "$GRC_PYTHON" scripts/run_feature_combos_clim_anom.py \
        --region "$REGION" \
        --save-dir "$OUTPUT_DIR"

    echo "Finished: $(date)"
done

#!/bin/bash
set -euo pipefail

# Portable terminal runner for the canonical Graph Reservoir RC workflow.
# No scheduler is required. The correct Python interpreters must be active or
# supplied with GRAPH_RC_GRC_PYTHON / GRAPH_RC_HYTEST_PYTHON.

WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$WORKFLOW_DIR/common_paths.sh"
cd "$REPO_ROOT"

RUN_PREPROCESSING="${RUN_PREPROCESSING:-1}"
RUN_GRC_HINDCASTS="${RUN_GRC_HINDCASTS:-1}"
RUN_PERSISTENCE="${RUN_PERSISTENCE:-1}"
RUN_ESN_FINAL="${RUN_ESN_FINAL:-1}"
RUN_POSTPROCESSING="${RUN_POSTPROCESSING:-1}"
RUN_FIGURES="${RUN_FIGURES:-1}"
RUN_OPTIMIZATION="${RUN_OPTIMIZATION:-0}"
RUN_FEATURE_COMBOS="${RUN_FEATURE_COMBOS:-0}"

require_01_flag() {
    local name="$1" value="$2"
    if [[ "$value" != "0" && "$value" != "1" ]]; then
        echo "ERROR: $name must be 0 or 1; got '$value'." >&2
        exit 2
    fi
}
for pair in \
    "RUN_PREPROCESSING:$RUN_PREPROCESSING" \
    "RUN_GRC_HINDCASTS:$RUN_GRC_HINDCASTS" \
    "RUN_PERSISTENCE:$RUN_PERSISTENCE" \
    "RUN_ESN_FINAL:$RUN_ESN_FINAL" \
    "RUN_POSTPROCESSING:$RUN_POSTPROCESSING" \
    "RUN_FIGURES:$RUN_FIGURES" \
    "RUN_OPTIMIZATION:$RUN_OPTIMIZATION" \
    "RUN_FEATURE_COMBOS:$RUN_FEATURE_COMBOS"
do
    require_01_flag "${pair%%:*}" "${pair##*:}"
done

run_stage() {
    local stage="$1"; shift
    echo
    echo "============================================================"
    echo "Running $stage"
    echo "============================================================"
    bash "$WORKFLOW_DIR/stages/$stage" "$@"
}

echo "Graph Reservoir RC direct terminal workflow"
echo "Repository:   $REPO_ROOT"
echo "Data root:    $DATA_ROOT"
echo "Scratch root: $SCRATCH_ROOT"
echo "GRC Python:   $GRC_PYTHON"
echo "HyTEST Python:$HYTEST_PYTHON"

if [[ "$RUN_PREPROCESSING" == "1" ]]; then
    run_stage 01_grc_preprocessing.sh
fi

# Optional expensive searches are independent provenance branches. They do not
# automatically replace the frozen configurations used by stages 03 and 06.
if [[ "$RUN_OPTIMIZATION" == "1" ]]; then
    : "${GRC_HPARAM_RUN_TAG:?Set GRC_HPARAM_RUN_TAG when RUN_OPTIMIZATION=1}"
    : "${ESN_HPARAM_RUN_TAG:?Set ESN_HPARAM_RUN_TAG when RUN_OPTIMIZATION=1}"
    RUN_FULL_HPARAM_OPT=YES run_stage 02_grc_hyperparameter_optimization.sh
    RUN_FULL_ESN_OPT=YES run_stage 05_reservoirpy_optimization.sh
fi

if [[ "$RUN_GRC_HINDCASTS" == "1" ]]; then
    run_stage 03_final_grc_hindcasts.sh
fi
if [[ "$RUN_PERSISTENCE" == "1" ]]; then
    run_stage 04_persistence_baselines.sh
fi
if [[ "$RUN_ESN_FINAL" == "1" ]]; then
    run_stage 06_reservoirpy_best_forecasts.sh
fi
if [[ "$RUN_FEATURE_COMBOS" == "1" ]]; then
    RUN_FULL_FEATURE_COMBOS=YES run_stage 07_feature_combo_experiments.sh
fi
if [[ "$RUN_POSTPROCESSING" == "1" ]]; then
    run_stage 08_final_postprocessing.sh
fi
if [[ "$RUN_FIGURES" == "1" ]]; then
    run_stage 09_paper_figures.sh
fi

echo
echo "Direct workflow complete."

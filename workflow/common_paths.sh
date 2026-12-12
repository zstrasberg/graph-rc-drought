#!/bin/bash
# Shared path configuration for Graph Reservoir RC Slurm workflows.
# Users may override any root before submission, e.g.
#   export GRAPH_RC_DATA_ROOT=/path/to/data
#   export GRAPH_RC_SCRATCH_ROOT=/path/to/large/output/root

WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Optional machine-local path configuration. This file is intentionally
# git-ignored so users can set persistent site-specific paths once without
# modifying the portable workflow.
if [[ -f "$WORKFLOW_DIR/local_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$WORKFLOW_DIR/local_env.sh"
fi

REPO_ROOT="${GRAPH_RC_REPO_ROOT:-$(cd "$WORKFLOW_DIR/.." && pwd)}"

# Existing reusable result artifacts that may live outside this checkout.
# Used primarily for validated prerequisite products such as full
# damped-persistence outputs.
REFERENCE_RESULTS_ROOT="${GRAPH_RC_REFERENCE_RESULTS_ROOT:-$REPO_ROOT/results}"


if [[ -n "${GRAPH_RC_SCRATCH_ROOT:-}" ]]; then
    SCRATCH_ROOT="$GRAPH_RC_SCRATCH_ROOT"
elif [[ -n "${SCRATCH:-}" ]]; then
    SCRATCH_ROOT="$SCRATCH/graph-rc-drought"
else
    SCRATCH_ROOT="$REPO_ROOT/scratch"
fi

if [[ -n "${GRAPH_RC_DATA_ROOT:-}" ]]; then
    DATA_ROOT="$GRAPH_RC_DATA_ROOT"
elif [[ -d "$SCRATCH_ROOT/data" ]]; then
    DATA_ROOT="$SCRATCH_ROOT/data"
elif [[ -d "$REPO_ROOT/data" ]]; then
    # Transition fallback for the historical layout.
    DATA_ROOT="$REPO_ROOT/data"
else
    DATA_ROOT="$SCRATCH_ROOT/data"
fi

RESULTS_ROOT="$REPO_ROOT/results"
FIGURES_ROOT="$REPO_ROOT/figures"
PAPER_FIGURE_ROOT="$FIGURES_ROOT/paper"
FINAL_GRC_FORECAST_ROOT="$SCRATCH_ROOT/forecasts_experiment11_final_for_paper"
FINAL_ESN_FORECAST_ROOT="$SCRATCH_ROOT/reservoirpy_baseline_forecasts"
SMOKE_ROOT="$SCRATCH_ROOT/smoke"

export REPO_ROOT SCRATCH_ROOT DATA_ROOT RESULTS_ROOT FIGURES_ROOT PAPER_FIGURE_ROOT
export FINAL_GRC_FORECAST_ROOT FINAL_ESN_FORECAST_ROOT SMOKE_ROOT


# Portable Python interpreter selection. These may be absolute interpreter
# paths from Conda/venv/container environments. If unset, use the active Python.
GRC_PYTHON="${GRAPH_RC_GRC_PYTHON:-python}"
HYTEST_PYTHON="${GRAPH_RC_HYTEST_PYTHON:-$GRC_PYTHON}"

GRAPH_RC_REGIONS=(
    san_joaquin
    rio_grande_elephant_butte
    smoky_hill
    puget_sound
    white_yampa
)

select_regions() {
    SELECTED_REGIONS=()
    if (( $# == 0 )); then
        SELECTED_REGIONS=("${GRAPH_RC_REGIONS[@]}")
        return
    fi

    local requested valid candidate
    for requested in "$@"; do
        valid=0
        for candidate in "${GRAPH_RC_REGIONS[@]}"; do
            if [[ "$requested" == "$candidate" ]]; then
                valid=1
                break
            fi
        done
        if (( valid == 0 )); then
            echo "ERROR: unknown region '$requested'." >&2
            echo "Valid regions: ${GRAPH_RC_REGIONS[*]}" >&2
            return 2
        fi
        SELECTED_REGIONS+=("$requested")
    done
}

export GRC_PYTHON HYTEST_PYTHON

export REFERENCE_RESULTS_ROOT

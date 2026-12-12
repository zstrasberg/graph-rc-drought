#!/bin/bash
set -euo pipefail

# ============================================================================
# Graph Reservoir RC Slurm workflow submitter
#
# Core paper reproduction stages are enabled by default.
# Expensive optimization / feature-combination experiments are opt-in.
#
# Examples
# --------
# Core workflow with frozen paper hyperparameters:
#   bash workflow/submit_slurm.sh
#
# Re-run only postprocessing + figures using existing upstream outputs:
#   RUN_PREPROCESSING=0 \
#   RUN_GRC_HINDCASTS=0 \
#   RUN_PERSISTENCE=0 \
#   RUN_ESN_FINAL=0 \
#   bash workflow/submit_slurm.sh
#
# Include full hyperparameter searches (independent reproducibility branches):
#   RUN_OPTIMIZATION=1 \
#   GRC_HPARAM_RUN_TAG=repro_YYYYMMDD \
#   ESN_HPARAM_RUN_TAG=repro_YYYYMMDD \
#   bash workflow/submit_slurm.sh
#
# Include the full feature-combination experiment:
#   RUN_FEATURE_COMBOS=1 \
#   bash workflow/submit_slurm.sh
#
# IMPORTANT:
# 02 and 05 are independent reproducibility branches. They do NOT automatically
# replace the frozen GRC config or canonical ReservoirPy best-JSON files used by
# 03 and 06. Therefore the core hindcast workflow does not depend on them.
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_paths.sh"
export GRAPH_RC_REPO_ROOT="$REPO_ROOT"
cd "$REPO_ROOT"

mkdir -p logs/workflow

# -----------------------------
# Stage toggles
# -----------------------------
RUN_PREPROCESSING="${RUN_PREPROCESSING:-1}"
RUN_GRC_HINDCASTS="${RUN_GRC_HINDCASTS:-1}"
RUN_PERSISTENCE="${RUN_PERSISTENCE:-1}"
RUN_ESN_FINAL="${RUN_ESN_FINAL:-1}"
RUN_POSTPROCESSING="${RUN_POSTPROCESSING:-1}"
RUN_FIGURES="${RUN_FIGURES:-1}"

# Expensive optional branches: OFF by default.
RUN_OPTIMIZATION="${RUN_OPTIMIZATION:-0}"
RUN_FEATURE_COMBOS="${RUN_FEATURE_COMBOS:-0}"

# -----------------------------
# Helpers
# -----------------------------
require_01_flag() {
    local name="$1"
    local value="$2"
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

submit_job() {
    local dep="$1"
    local file="$2"
    shift 2

    local cmd=(sbatch --parsable)

    if [[ -n "$dep" ]]; then
        cmd+=(--dependency="afterok:${dep}")
    fi

    # Any remaining arguments are additional sbatch options, such as --export.
    if (( "$#" > 0 )); then
        cmd+=("$@")
    fi

    cmd+=("${SCRIPT_DIR}/slurm/${file}")

    local result
    result="$("${cmd[@]}")"

    # Some Slurm installations return JOBID;CLUSTER with --parsable.
    echo "${result%%;*}"
}

join_deps() {
    local joined=""
    local dep
    for dep in "$@"; do
        if [[ -n "$dep" ]]; then
            if [[ -n "$joined" ]]; then
                joined="${joined}:${dep}"
            else
                joined="$dep"
            fi
        fi
    done
    echo "$joined"
}

echo "============================================================"
echo "Submitting Graph Reservoir RC workflow"
echo "Repository: $REPO_ROOT"
echo "============================================================"

# ============================================================================
# 01. Preprocessing
# ============================================================================
if [[ "$RUN_PREPROCESSING" == "1" ]]; then
    PREP="$(submit_job "" 01_grc_preprocessing.sbatch)"
    echo "01 preprocessing:                  $PREP"
else
    PREP=""
    echo "01 preprocessing:                  skipped (existing processed data assumed)"
fi

# ============================================================================
# Optional optimization branches: 02 and 05
# These do not feed the frozen-paper core workflow automatically.
# ============================================================================
if [[ "$RUN_OPTIMIZATION" == "1" ]]; then
    : "${GRC_HPARAM_RUN_TAG:?Set GRC_HPARAM_RUN_TAG when RUN_OPTIMIZATION=1}"
    : "${ESN_HPARAM_RUN_TAG:?Set ESN_HPARAM_RUN_TAG when RUN_OPTIMIZATION=1}"

    GRC_OPT="$(submit_job \
        "$PREP" \
        02_grc_hyperparameter_optimization.sbatch \
        --export="ALL,RUN_FULL_HPARAM_OPT=YES,GRC_HPARAM_RUN_TAG=${GRC_HPARAM_RUN_TAG}")"

    ESN_OPT="$(submit_job \
        "$PREP" \
        05_reservoirpy_optimization.sbatch \
        --export="ALL,RUN_FULL_ESN_OPT=YES,ESN_HPARAM_RUN_TAG=${ESN_HPARAM_RUN_TAG}")"

    echo "02 GRC optimization array:         $GRC_OPT"
    echo "05 ReservoirPy optimization array: $ESN_OPT"
    echo "   NOTE: optimization branches do not automatically replace frozen paper configs."
else
    GRC_OPT=""
    ESN_OPT=""
    echo "02 GRC optimization:               skipped (opt-in)"
    echo "05 ReservoirPy optimization:       skipped (opt-in)"
fi

# ============================================================================
# 03. Final GRC hindcasts
# ============================================================================
if [[ "$RUN_GRC_HINDCASTS" == "1" ]]; then
    GRC="$(submit_job "$PREP" 03_final_grc_hindcasts.sbatch)"
    echo "03 final GRC hindcast array:       $GRC"
else
    GRC=""
    echo "03 final GRC hindcasts:            skipped (existing outputs assumed)"
fi

# ============================================================================
# 04. Persistence baselines
# ============================================================================
if [[ "$RUN_PERSISTENCE" == "1" ]]; then
    PERSIST="$(submit_job "$PREP" 04_persistence_baselines.sbatch)"
    echo "04 persistence baselines:          $PERSIST"
else
    PERSIST=""
    echo "04 persistence baselines:          skipped (existing outputs assumed)"
fi

# ============================================================================
# 06. ReservoirPy winning-model forecasts
# Uses canonical frozen best JSONs under src/configs/reservoirpy/.
# ============================================================================
if [[ "$RUN_ESN_FINAL" == "1" ]]; then
    ESN_FINAL="$(submit_job "$PREP" 06_reservoirpy_best_forecasts.sbatch)"
    echo "06 ReservoirPy final forecasts:    $ESN_FINAL"
else
    ESN_FINAL=""
    echo "06 ReservoirPy final forecasts:    skipped (existing outputs assumed)"
fi

# ============================================================================
# 07. Feature-combination experiment (optional, expensive)
# ============================================================================
if [[ "$RUN_FEATURE_COMBOS" == "1" ]]; then
    FEATURE="$(submit_job \
        "$PREP" \
        07_feature_combo_experiments.sbatch \
        --export="ALL,RUN_FULL_FEATURE_COMBOS=YES")"
    echo "07 feature combinations:           $FEATURE"
else
    FEATURE=""
    echo "07 feature combinations:           skipped (opt-in)"
fi

# ============================================================================
# 08. Final postprocessing
# Wait only for upstream stages that were actually submitted in this invocation.
# If a stage was skipped, existing outputs are assumed.
# ============================================================================
if [[ "$RUN_POSTPROCESSING" == "1" ]]; then
    POST_DEPS="$(join_deps "$GRC" "$PERSIST" "$ESN_FINAL")"
    POST="$(submit_job "$POST_DEPS" 08_final_postprocessing.sbatch)"
    echo "08 final postprocessing:           $POST"
else
    POST=""
    echo "08 final postprocessing:           skipped"
fi

# ============================================================================
# 09. Paper figures
# Wait for postprocessing if submitted, and for feature combos if regenerated.
# If feature combos are skipped, Figure 5 may use the preserved historical
# combined CSV fallback.
# ============================================================================
if [[ "$RUN_FIGURES" == "1" ]]; then
    FIG_DEPS="$(join_deps "$POST" "$FEATURE")"
    FIGS="$(submit_job "$FIG_DEPS" 09_paper_figures.sbatch)"
    echo "09 paper figures:                  $FIGS"
else
    FIGS=""
    echo "09 paper figures:                  skipped"
fi

echo "============================================================"
echo "Submission complete."
echo "Monitor with: squeue -u $USER"
echo "Logs: logs/workflow/"
echo "============================================================"

#!/bin/bash
#SBATCH --job-name=grc_hparam
#SBATCH --output=logs/workflow/grc_hparam_%A_%a.log
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --array=0-4
#SBATCH --mem=495G
#SBATCH --partition=geodef
#SBATCH --time=48:00:00

set -euo pipefail

# Slurm copies the submitted script into a temporary spool directory, so
# BASH_SOURCE[0] cannot be used to locate repository files at runtime.
if [[ -z "${GRAPH_RC_REPO_ROOT:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/workflow/slurm/common_slurm.sh" ]]; then
        export GRAPH_RC_REPO_ROOT="$SLURM_SUBMIT_DIR"
    else
        echo "ERROR: Cannot locate repository root." >&2
        echo "Submit from the repository root or export GRAPH_RC_REPO_ROOT first." >&2
        exit 2
    fi
fi

source "$GRAPH_RC_REPO_ROOT/workflow/slurm/common_slurm.sh"
source "$GRAPH_RC_REPO_ROOT/workflow/common_paths.sh"
cd "$REPO_ROOT"
mkdir -p logs/workflow

REGION="${GRAPH_RC_REGIONS[$SLURM_ARRAY_TASK_ID]}"
bash "$REPO_ROOT/workflow/stages/02_grc_hyperparameter_optimization.sh" "$REGION"

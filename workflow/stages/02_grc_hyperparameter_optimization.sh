#!/bin/bash
set -euo pipefail

if [[ "${RUN_FULL_HPARAM_OPT:-NO}" != "YES" ]]; then
    echo "Refusing to run full GRC hyperparameter optimization."
    echo "To run intentionally:"
    echo "  RUN_FULL_HPARAM_OPT=YES GRC_HPARAM_RUN_TAG=<unique_tag> bash workflow/stages/02_grc_hyperparameter_optimization.sh [region ...]"
    exit 2
fi
: "${GRC_HPARAM_RUN_TAG:?GRC_HPARAM_RUN_TAG must be set to a unique run name}"

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
cd "$REPO_ROOT"
select_regions "$@"
export GRC_HPARAM_RUN_TAG

for REGION in "${SELECTED_REGIONS[@]}"; do
    export REGION
    echo "=== GRC hyperparameter optimization ==="
    echo "Region:  $REGION"
    echo "Run tag: $GRC_HPARAM_RUN_TAG"
    echo "Start:   $(date)"

    "$GRC_PYTHON" - <<'PYCODE'
import os
from pathlib import Path

import pandas as pd

from src.hparam_opt.hyperparam_opt_clim_anom import (
    GraphReservoirOptunaOptimizer,
)

region = os.environ["REGION"]
run_tag = os.environ["GRC_HPARAM_RUN_TAG"]

periods = pd.read_csv("src/configs/hparam_opt_periods_3mo.csv")
end_dates = (
    pd.to_datetime(
        periods.loc[periods["region"] == region, "end"]
    )
    .dt.strftime("%Y-%m-%d")
    .tolist()
)

if len(end_dates) != 12:
    raise ValueError(
        f"{region}: expected 12 optimization periods, "
        f"found {len(end_dates)}"
    )

var_names = [
    "PREC_ACC_NC",
    "PET",
    "T2",
    "PSFC",
    "NET_RADIATION",
    "MLCAPE",
    "WIND_2M",
    "VPD",
    "SNOW",
    "SMOIS_TOP_1M",
    "HGT",
    "NINO34_13week",
    "AMO_26week",
    "PDO_26week",
    "SPEI3",
]

normalization_methods = {
    "PREC_ACC_NC": "clim_anom",
    "PET": "clim_anom",
    "T2": "clim_anom",
    "PSFC": "clim_anom",
    "NET_RADIATION": "clim_anom",
    "MLCAPE": "clim_anom",
    "WIND_2M": "clim_anom",
    "VPD": "clim_anom",
    "SNOW": "clim_anom",
    "SMOIS_TOP_1M": "clim_anom",
    "HGT": "global",
    "NINO34_13week": "global",
    "AMO_26week": "global",
    "PDO_26week": "global",
    "SPEI3": "gridcell",
}

constants = dict(
    region=region,
    var_names=var_names,
    start_date="1980-01-01",
    n_rollout_weeks=13,
    n_warmup_weeks=104,
    k_knn=8,
    seeds=[5, 6, 7, 8, 9],
    device="cpu",
    target_var="SPEI3",
    ridge_n_sample_nodes=125,
    ridge_sample_seed=0,
    ridge_tol=1e-3,
    ridge_max_iter=300,
    ridge_lsqr_threshold_gb=1.0,
    normalization_methods=normalization_methods,
    default_normalization="gridcell",
    use_clim_anom=False,
    predict_train_period=False,
)

results_dir = (
    Path(os.environ["RESULTS_ROOT"])
    / "hparam_reproduction_runs"
    / run_tag
    / f"final_for_paper_{region}"
    / region
)

# Never silently append to or resume an existing study.
if results_dir.exists():
    raise FileExistsError(
        "Refusing to reuse an existing hyperparameter optimization "
        f"directory:\n{results_dir}\n"
        "Choose a new GRC_HPARAM_RUN_TAG."
    )

study_name = f"grc_experiment11_reproduction_{run_tag}_{region}"

optimizer = GraphReservoirOptunaOptimizer(
    constants=constants,
    end_dates=end_dates,
    results_dir=str(results_dir),
    study_name=study_name,
)

optimizer.run(
    n_trials=100,
    n_jobs=1,
)
PYCODE

    echo "Finished region $REGION: $(date)"
done

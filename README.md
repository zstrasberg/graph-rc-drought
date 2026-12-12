# Graph Reservoir Computing for Subseasonal Drought Forecasting

This repository contains the code used to develop and evaluate a graph reservoir computing (GRC) framework for subseasonal drought forecasting. The model predicts 13-week Standardized Precipitation Evapotranspiration Index (SPEI3) using gridded hydroclimate variables and large-scale climate indices across five HUC6 basins in the western and central United States.

The repository contains the workflow used to preprocess the data, generate retrospective GRC forecasts, construct persistence and echo-state-network baselines, calculate forecast verification statistics, and generate the manuscript figures.

## Study regions

The analysis includes five HUC6 basins selected to represent contrasting hydroclimatic regimes:

- **San Joaquin** — HUC6 **180400**
- **Rio Grande–Elephant Butte** — HUC6 **130202**
- **Smoky Hill** — HUC6 **102600**
- **Puget Sound** — HUC6 **171100**
- **White–Yampa** — HUC6 **140500**

The basin definitions and associated CONUS404 mask paths are specified in `src/configs/regions.yaml`.

## Forecast experiment

The final GRC experiment uses:

- weekly 8-km regional hydroclimate data;
- retrospective forecasts from 2000–2024;
- forecast initializations in January, April, July, and October;
- a 13-week forecast horizon;
- a 104-week reservoir warmup;
- an 8-nearest-neighbor spatial graph;
- five GRC ensemble members;
- SPEI3 as the primary drought-prediction target.

The model uses 14 hydroclimate and climate predictors in addition to SPEI3. Final GRC hyperparameters for each region are frozen in:

```text
src/configs/grc_forecast_config_clim_anom.yaml
```

Final ReservoirPy echo-state-network parameters are frozen in:

```text
src/configs/reservoirpy/
```

These configuration files are treated as inputs to the final reproduction workflow rather than as generated results.

## Repository structure

```text
graph-rc-drought/
├── environments/        Conda environment specifications
├── scripts/             Analysis, preprocessing, and figure entry points
├── src/                 Core model and preprocessing implementations
│   ├── configs/         Frozen experiment configuration
│   ├── forecasting/
│   ├── hparam_opt/
│   ├── networks/
│   ├── persistence_model/
│   ├── preprocessing/
│   └── reservoirpy_baseline/
└── workflow/
    ├── stages/           Scheduler-independent workflow stages
    ├── slurm/            Slurm wrappers and resource specifications
    ├── run_all.sh
    └── submit_slurm.sh
```

Large input datasets, forecast cubes, optimization databases, generated figures, and other runtime outputs are intentionally not version-controlled.

## Data and output locations

The workflow separates the repository itself from large data and generated model output using five logical roots:

- `REPO_ROOT` — source code, configuration, and workflow files;
- `DATA_ROOT` — downloaded and processed input data;
- `SCRATCH_ROOT` — large forecast products and temporary computational output;
- `RESULTS_ROOT` — newly generated analysis products for the current checkout;
- `REFERENCE_RESULTS_ROOT` — validated prerequisite results that may live outside the current checkout.

The corresponding environment variables are:

```bash
GRAPH_RC_REPO_ROOT
GRAPH_RC_DATA_ROOT
GRAPH_RC_SCRATCH_ROOT
GRAPH_RC_REFERENCE_RESULTS_ROOT
```

`GRAPH_RC_REPO_ROOT` normally does not need to be set because the repository location is inferred automatically.

For example:

```bash
export GRAPH_RC_DATA_ROOT=/path/to/graph-rc-drought-data
export GRAPH_RC_SCRATCH_ROOT=/path/to/graph-rc-drought-scratch
# Optional: reuse validated prerequisite analysis products from another checkout
export GRAPH_RC_REFERENCE_RESULTS_ROOT=/path/to/graph-rc-drought-results
```

On systems that define `$SCRATCH`, the default scratch location is:

```text
$SCRATCH/graph-rc-drought
```

and the default data location is:

```text
$SCRATCH/graph-rc-drought/data
```

For compatibility with the original project layout, an existing `<repository>/data` directory is also recognized.

The expected data structure is:

```text
DATA_ROOT/
├── huc6_nc_files/
├── regions/
│   ├── puget_sound/
│   ├── rio_grande_elephant_butte/
│   ├── san_joaquin/
│   ├── smoky_hill/
│   └── white_yampa/
└── teleconnections/
```

## Software environments

Two Conda environment specifications are provided:

```text
environments/torch_grc_env_minimal.yml
environments/new_hytest_env_minimal.yml
```

The primary environment contains the GRC modeling, ReservoirPy baseline, statistical-analysis, and plotting dependencies. The second environment contains the geospatial and data-access packages used for CONUS404 preprocessing and study-area mapping.

They can be created with:

```bash
conda env create -f environments/torch_grc_env_minimal.yml
conda env create -f environments/new_hytest_env_minimal.yml
```

The portable workflow scripts do not require specific Conda environment names. Python interpreters can instead be supplied explicitly:

```bash
export GRAPH_RC_GRC_PYTHON=/path/to/grc/environment/bin/python
export GRAPH_RC_HYTEST_PYTHON=/path/to/geospatial/environment/bin/python
```

If these variables are not set, the workflow uses the active `python` executable.

## Workflow

The scientific workflow is divided into nine stages:

```text
01  Data preprocessing
02  GRC hyperparameter optimization          optional / expensive
03  Final GRC hindcasts
04  Persistence baselines
05  ReservoirPy hyperparameter optimization  optional / expensive
06  Final ReservoirPy forecasts
07  Feature-combination experiments          optional / expensive
08  Final postprocessing and verification
09  Manuscript figures
```

The core workflow used to reproduce the frozen paper experiment is:

```text
01
├── 03
├── 04
└── 06
     ↓
08
↓
09
```

Stages 02 and 05 reproduce the hyperparameter-search procedures but do **not** automatically overwrite the frozen configurations used by stages 03 and 06.

Stage 07 reproduces the feature-combination analysis and is not required for the main forecast-generation pipeline unless that analysis is being regenerated.

## Running from a terminal

The canonical stage implementations are ordinary shell scripts and do not depend on a workload scheduler.

To run the core workflow:

```bash
bash workflow/run_all.sh
```

Individual stages can also be run directly:

```bash
bash workflow/stages/04_persistence_baselines.sh
```

Region-dependent stages accept one or more region names:

```bash
bash workflow/stages/03_final_grc_hindcasts.sh san_joaquin
```

If no region is supplied, all five regions are processed sequentially.

Already-completed portions of the workflow can be disabled with environment flags. For example:

```bash
RUN_PREPROCESSING=0 \
RUN_GRC_HINDCASTS=0 \
RUN_PERSISTENCE=0 \
RUN_ESN_FINAL=0 \
bash workflow/run_all.sh
```

## Running with Slurm

Thin Slurm wrappers are provided separately from the scientific stage scripts:

```bash
bash workflow/submit_slurm.sh
```

The `.sbatch` files contain scheduler-specific resource requests and call the same portable stage scripts used by direct terminal execution. Scientific commands are therefore not duplicated between the scheduler-independent and Slurm workflows.

The provided Slurm resource specifications were validated on the University of New Mexico CARC systems and are site-specific. They may need to be modified for another HPC system.

In particular, the final GRC hindcasts require substantial memory. The validated CARC configuration uses Easley `bigmem` nodes for the final GRC model runs.

## Optional optimization branches

The GRC and ReservoirPy hyperparameter searches are disabled by default because they are computationally expensive.

They can be enabled with:

```bash
RUN_OPTIMIZATION=1 \
GRC_HPARAM_RUN_TAG=reproduction_run \
ESN_HPARAM_RUN_TAG=reproduction_run \
bash workflow/run_all.sh
```

These searches create new optimization results but do not replace the frozen parameter sets used by the main reproduction workflow.

The feature-combination experiment can be enabled separately:

```bash
RUN_FEATURE_COMBOS=1 bash workflow/run_all.sh
```

## Smoke tests

The smoke tests are reduced **integration tests**. They verify software configuration, data interfaces, path handling, and execution of the major computational components on small workloads. They do **not** reproduce or validate the manuscript's full numerical results; full manuscript reproduction uses the complete workflow and frozen experiment configurations.

| Test | What it exercises | What a pass demonstrates |
| --- | --- | --- |
| Preprocessing | CONUS404 downloader initialization, a small 4-km to 8-km coarsening case, SPEI3 calculation, and teleconnection concatenation | The preprocessing components can operate together on realistic input data |
| GRC | The final GRC configuration and forecast runner for one region, one start window, and one seed | The final GRC implementation can initialize, train, and produce a forecast using the frozen paper configuration |
| Persistence | The canonical damped- and raw-persistence implementations for one real forecast case | Both baselines produce the expected 13 forecast leads; raw persistence satisfies its invariance check; damped persistence is numerically distinct |
| ReservoirPy | The final ReservoirPy runner and a frozen region-specific best-parameter JSON for one date and one seed | The ESN baseline can load its frozen configuration and execute a real forecast |

Without a scheduler:

```bash
bash workflow/run_smoke_tests.sh
```

On a Slurm system, individual smoke-test wrappers are available under:

```text
workflow/slurm/
```

The Slurm dependency/submission logic itself can be tested without submitting real jobs:

```bash
bash workflow/submit_slurm_smoke_test.sh
```

## Generated outputs

Large forecast products are written outside the repository under `SCRATCH_ROOT`.

Small derived analysis products are written under:

```text
results/
```

Manuscript-ready figures are written under:

```text
figures/paper/
```

Both directories are generated by the workflow and are excluded from version control.

## Reproducibility notes

The final manuscript workflow uses frozen GRC and ReservoirPy parameter configurations. Re-running the optimization stages may produce different selected hyperparameters because optimization and reservoir construction contain stochastic components.

The final GRC experiment uses five random reservoir seeds. Evaluation and manuscript figures use the resulting ensemble forecasts.

The primary benchmark is damped persistence. Raw persistence is retained as a supplementary baseline.

## Repository status

This repository contains research code associated with a manuscript in preparation. The workflow has been reorganized for portability so that the scientific stages can be run directly from a Linux terminal or through separate Slurm wrappers.

Before archival/public release, the cleaned workflow will undergo a final end-to-end smoke and integration validation.

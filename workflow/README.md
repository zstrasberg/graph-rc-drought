# Workflow

The scientific workflow is scheduler-independent. The canonical stage logic lives
in `workflow/stages/*.sh` and can be run directly from a normal Linux terminal.
Slurm support is provided separately through thin wrappers in `workflow/slurm/`.

## Execution modes

### Generic terminal / no scheduler

Run the core paper workflow directly:

```bash
bash workflow/run_all.sh
```

Each stage can also be run independently, for example:

```bash
bash workflow/stages/04_persistence_baselines.sh
bash workflow/stages/03_final_grc_hindcasts.sh san_joaquin
```

Stages that operate by region accept zero or more region names. With no region
arguments they process all five study regions sequentially.

### Slurm / CARC

Submit the same scientific stages using Slurm:

```bash
bash workflow/submit_slurm.sh
```

The `.sbatch` files contain only scheduler/resource configuration plus a call to
the corresponding portable stage script. The scientific commands are therefore
not duplicated between terminal and Slurm execution.

## Python environments

Stage scripts do not load modules or activate Conda environments. They use two
configurable interpreter variables:

```bash
GRAPH_RC_GRC_PYTHON
GRAPH_RC_HYTEST_PYTHON
```

If unset, both default to the active `python` executable. A generic user may
activate an environment containing all dependencies, or point these variables to
specific Python executables, for example:

```bash
export GRAPH_RC_GRC_PYTHON=/path/to/grc-env/bin/python
export GRAPH_RC_HYTEST_PYTHON=/path/to/geospatial-env/bin/python
bash workflow/run_all.sh
```

The CARC Slurm adapter (`workflow/slurm/common_slurm.sh`) resolves the provided
`torch_grc_env` and `new_hytest_env` Conda environments automatically. This is
CARC-specific wrapper logic, not part of the scientific stages.

## Paths

The workflow recognizes:

```bash
GRAPH_RC_REPO_ROOT
GRAPH_RC_DATA_ROOT
GRAPH_RC_SCRATCH_ROOT
GRAPH_RC_REFERENCE_RESULTS_ROOT
```

The repository root is inferred automatically in normal use. Large model outputs
default to `$SCRATCH/graph-rc-drought` when `$SCRATCH` is available. During the
current data migration, an existing `<repo>/data` directory remains a supported
fallback if scratch data have not yet been moved. `GRAPH_RC_REFERENCE_RESULTS_ROOT`
may point to validated prerequisite analysis artifacts from another checkout; new
analysis products are still written to the current repository's `results/` tree.

## Stages

```text
01  preprocessing
02  GRC optimization                 optional / expensive
03  final GRC hindcasts
04  persistence baselines
05  ReservoirPy optimization        optional / expensive
06  final ReservoirPy forecasts
07  feature combinations            optional / expensive
08  final postprocessing
09  paper figures
```

Core workflow:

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

Stages 02 and 05 are independent provenance branches. They do not automatically
replace the frozen GRC configuration or ReservoirPy best-parameter JSON files
used by stages 03 and 06.

## Optional branches and partial reruns

Skip already-completed upstream stages in either execution mode with the same
environment variables, for example:

```bash
RUN_PREPROCESSING=0 \
RUN_GRC_HINDCASTS=0 \
RUN_PERSISTENCE=0 \
RUN_ESN_FINAL=0 \
bash workflow/run_all.sh
```

For Slurm, use the same flags with `workflow/submit_slurm.sh`.

Run the full optimization branches only when explicitly requested:

```bash
RUN_OPTIMIZATION=1 \
GRC_HPARAM_RUN_TAG=repro_YYYYMMDD \
ESN_HPARAM_RUN_TAG=repro_YYYYMMDD \
bash workflow/run_all.sh
```

Run the feature-combination experiment with:

```bash
RUN_FEATURE_COMBOS=1 bash workflow/run_all.sh
```

## Smoke tests

Direct smoke stages are under `workflow/stages/smoke/`. A generic terminal can
run them sequentially with:

```bash
bash workflow/run_smoke_tests.sh
```

On CARC, submit individual Slurm smoke wrappers from `workflow/slurm/`, e.g.:

```bash
sbatch workflow/slurm/03_grc_smoke_test.sbatch
```

The Slurm submission dependency graph itself can be tested without submitting
real jobs:

```bash
bash workflow/submit_slurm_smoke_test.sh
```

## CARC resource notes

The validated CARC configuration uses Easley `bigmem` for final GRC hindcasts
(950 GB requested) and Hopper `geodef` for most other major stages. These values
are site-specific and intentionally isolated inside `workflow/slurm/*.sbatch`.
They are not requirements of the generic terminal workflow.

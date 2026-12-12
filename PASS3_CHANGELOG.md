# Pass 3 portability cleanup — candidate v1

Starting point: `graph-rc-drought_pass3_core_unchanged.zip`

## Changes made

- Added `src/paths.py` as the single Python path configuration layer.
- Added `workflow/common_paths.sh` as the single Slurm/shell path configuration layer.
- Established repository, external-data, and external-scratch roots.
- Added transition-safe data-root behavior so the historical `<repo>/data` layout still works until data are moved.
- Removed hard-coded personal CARC paths from the canonical candidate.
- Moved the five frozen ReservoirPy best-parameter JSON files into `src/configs/reservoirpy/`.
- Renamed `pass2_sbatch_bundle/` to `workflow/` and renamed the master scripts to `run_all.sh` and `run_all_smoke_test.sh`.
- Standardized paper figure output to `figures/paper/` and diagnostics under `figures/diagnostics/`.
- Removed machine-specific Conda `prefix:` entries from the minimal environment YAMLs.
- Added a project README, workflow README, and `.gitignore`.
- Updated preprocessing, dataloading, forecasting, persistence, postprocessing, and figure scripts to use shared path roots.
- Restored generation of `results/climatology/regional_driest_rainiest_3month_periods.csv` in Figure 2 so Figure 9 no longer depends on an old leftover CSV.

## Validation completed here

- `python -m compileall -q src scripts`: PASS
- `bash -n` on all workflow `.sh` and `.sbatch` files: PASS
- master fake-Slurm smoke test: PASS
- grep for personal absolute paths: no hits
- grep for old `figures_second_draft`, `figures_third_draft`, and `pass2_sbatch_bundle`: no hits

## Validation intentionally deferred to CARC

After the remaining Pass 3 cleanup is finished, rerun the real stage smoke tests on CARC. No expensive full optimization reruns are needed solely because of this portability refactor.

## Data migration

The code does not require the data to be moved immediately. While `<repo>/data` exists and scratch data do not, it remains a supported fallback.

When ready, set the desired scratch root and move the data, for example:

```bash
export GRAPH_RC_SCRATCH_ROOT=/path/to/graph-rc-drought-scratch
mkdir -p "$GRAPH_RC_SCRATCH_ROOT"
mv /path/to/current/repo/data "$GRAPH_RC_SCRATCH_ROOT/data"
```

Or set the data root independently:

```bash
export GRAPH_RC_DATA_ROOT=/path/to/data
```


## Dual terminal / Slurm execution refactor

- Moved canonical scientific stage logic into `workflow/stages/*.sh`.
- Added direct terminal master runner: `workflow/run_all.sh`.
- Added direct smoke runner: `workflow/run_smoke_tests.sh`.
- Moved Slurm-specific wrappers into `workflow/slurm/*.sbatch`.
- Added `workflow/submit_slurm.sh` for dependency-aware Slurm submission.
- Added `workflow/submit_slurm_smoke_test.sh` for fake-Slurm dependency validation.
- Added `workflow/slurm/common_slurm.sh` to isolate CARC-specific module/Conda setup.
- Stage scripts no longer load modules or activate named Conda environments.
- Added configurable Python interpreter variables `GRAPH_RC_GRC_PYTHON` and `GRAPH_RC_HYTEST_PYTHON`.
- Region-array stages now also accept region names directly from the terminal.
- Removed hard-coded email notification settings from Slurm wrappers.
- Preserved the existing core dependency structure and optional-stage safeguards.

Validation after refactor:
- all workflow shell/SBatch files: `bash -n` PASS
- canonical Python code: compile PASS
- fake-Slurm dependency smoke test: PASS
- personal absolute-path grep: no hits
- stale workflow-path grep: no hits

## README and environment cleanup

- Replaced the top-level README with an advisor/reviewer-facing repository guide.
- Added the five study-basin HUC6 identifiers:
  - San Joaquin: 180400
  - Rio Grande–Elephant Butte: 130202
  - Smoky Hill: 102600
  - Puget Sound: 171100
  - White–Yampa: 140500
- Removed the stale `readme/README_methods.md`; the manuscript Methods section remains the authoritative scientific methods description.
- Restored `reservoirpy==0.4.2` to `torch_grc_env_minimal.yml`. This exact version was present in the original full `torch_grc_env.yml` but was accidentally omitted from the minimal environment specification.

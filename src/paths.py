"""Central path configuration for the Graph Reservoir Computing drought project.

Large input data and large model outputs are intentionally kept outside the
Git repository. Paths can be overridden with environment variables:

    GRAPH_RC_DATA_ROOT
    GRAPH_RC_SCRATCH_ROOT
    GRAPH_RC_REPO_ROOT   (mainly useful for shell workflow parity)
    GRAPH_RC_REFERENCE_RESULTS_ROOT

Python normally infers the repository root from this file, so
GRAPH_RC_REPO_ROOT is not required for ordinary use.
"""
from __future__ import annotations

import os
from pathlib import Path

_INFERRED_REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ.get("GRAPH_RC_REPO_ROOT", _INFERRED_REPO_ROOT)).expanduser().resolve()


def _scratch_root() -> Path:
    explicit = os.environ.get("GRAPH_RC_SCRATCH_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()

    carc_scratch = os.environ.get("SCRATCH")
    if carc_scratch:
        return (Path(carc_scratch).expanduser() / "graph-rc-drought").resolve()

    return (REPO_ROOT / "scratch").resolve()


SCRATCH_ROOT = _scratch_root()


def _data_root() -> Path:
    explicit = os.environ.get("GRAPH_RC_DATA_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()

    scratch_candidate = SCRATCH_ROOT / "data"
    repo_candidate = REPO_ROOT / "data"

    # Transition-friendly behavior: prefer data already moved to scratch, but
    # continue to support the historical repo/data layout until it is moved.
    if scratch_candidate.exists():
        return scratch_candidate.resolve()
    if repo_candidate.exists():
        return repo_candidate.resolve()

    # New installations should place large data under scratch.
    return scratch_candidate.resolve()


DATA_ROOT = _data_root()
# RESULTS_ROOT is where this checkout writes newly generated analysis products.
RESULTS_ROOT = REPO_ROOT / "results"
# REFERENCE_RESULTS_ROOT is where downstream steps may read validated prerequisite
# artifacts produced by an earlier/full run (for example persistence baselines or
# optional feature-combination experiments). It defaults to this checkout's results
# tree, so ordinary fresh reproductions do not require a separate location.
REFERENCE_RESULTS_ROOT = Path(
    os.environ.get("GRAPH_RC_REFERENCE_RESULTS_ROOT", RESULTS_ROOT)
).expanduser().resolve()
FIGURES_ROOT = REPO_ROOT / "figures"
PAPER_FIGURES_ROOT = FIGURES_ROOT / "paper"


def result_input_path(*parts: str) -> Path:
    """Resolve a prerequisite analysis artifact.

    Prefer an artifact produced in the current checkout. If it is absent, fall
    back to GRAPH_RC_REFERENCE_RESULTS_ROOT. This lets a fresh full reproduction
    naturally consume its own Stage 04/07 products while allowing a cleaned
    checkout to reuse validated prerequisite outputs from an earlier run.
    """
    current = RESULTS_ROOT.joinpath(*parts)
    if current.exists():
        return current.resolve()
    return REFERENCE_RESULTS_ROOT.joinpath(*parts).resolve()

FINAL_GRC_FORECAST_ROOT = SCRATCH_ROOT / "forecasts_experiment11_final_for_paper"
FINAL_ESN_FORECAST_ROOT = SCRATCH_ROOT / "reservoirpy_baseline_forecasts"
SMOKE_ROOT = SCRATCH_ROOT / "smoke"


def processed_region_file(region: str, *, eight_km: bool = True) -> Path:
    suffix = "_weekly_19791007_20241006_8km.nc" if eight_km else "_weekly_19791007_20241006.nc"
    return DATA_ROOT / "regions" / region / "processed" / f"{region}{suffix}"

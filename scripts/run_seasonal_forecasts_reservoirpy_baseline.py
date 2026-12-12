#!/usr/bin/env python3
"""
Run the selected ReservoirPy ESN baseline over the 12 common evaluation periods
and 5 seeds, saving the normalized forecasts for later ensemble/error analysis.

This script does NOT optimize hyperparameters. It reads each region's winning
`*_best.json` file produced by `scripts/optimize_reservoirpy.py`, then reruns
only that winning configuration for the dates/seeds recorded in the JSON.

Default output layout
---------------------
<output-root>/
  <region>/
    <end-date>/
      seed_5/
        forecast_normalized.npz
        metrics.json
      ...
    run_manifest.json

Each `forecast_normalized.npz` contains:
  predictions   : normalized ESN forecast [lead, variable, node]
  truth         : normalized verification truth [lead, variable, node]
  valid_mask    : 2-D valid-grid mask from the GraphRC DataModule
  sampled_nodes : ridge-readout sampled node indices
  dates         : 13 forecast valid dates
  variables     : configured predictor/target names

The saved forecasts are intended to be consumed later by a separate
postprocessing script that:
  1. averages predictions across seeds first,
  2. calculates ensemble-mean nRMSE/MSE,
  3. compares the ESN and GRC against damped persistence,
  4. computes MSESS_DP and Table 3.

Example
-------
From the repository root:

    python scripts/run_seasonal_forecasts_reservoirpy_baseline.py

One region:

    python scripts/run_seasonal_forecasts_reservoirpy_baseline.py \
        --regions puget_sound

Custom scratch output:

    python scripts/run_seasonal_forecasts_reservoirpy_baseline.py \
        --output-root /path/to/scratch/reservoirpy_baseline_forecasts
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.networks.dataloaders_3options import DataModule
from src.paths import FINAL_ESN_FORECAST_ROOT
from src.reservoirpy_baseline.reservoirpy_esn import (
    ESNConfig,
    SpatialIndependentESN,
)


ALL_REGIONS = (
    "san_joaquin",
    "rio_grande_elephant_butte",
    "smoky_hill",
    "puget_sound",
    "white_yampa",
)

# All five study regions now have completed 12-date/5-seed
# ReservoirPy optimization studies.
DEFAULT_REGIONS = ALL_REGIONS

DEFAULT_OPTUNA_DIR = ROOT / "src" / "configs" / "reservoirpy"

# Same scratch family as the final GRC hindcasts, but kept in its own tree.
DEFAULT_OUTPUT_ROOT = FINAL_ESN_FORECAST_ROOT

DEFAULT_CONFIG = ROOT / "src" / "configs" / "grc_forecast_config_clim_anom.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--regions",
        nargs="+",
        choices=ALL_REGIONS,
        default=list(DEFAULT_REGIONS),
        help=(
            "Regions to run. Default: all five study regions."
        ),
    )
    p.add_argument(
        "--optuna-dir",
        type=Path,
        default=DEFAULT_OPTUNA_DIR,
        help="Directory containing region-specific *_best.json files.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="GraphRC forecast config used for data loading/normalization.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Scratch root for saved ReservoirPy forecasts.",
    )
    p.add_argument(
        "--chunk-nodes",
        type=int,
        default=256,
        help="Node chunk size passed to SpatialIndependentESN.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs that already contain forecast_normalized.npz.",
    )
    p.add_argument(
        "--max-dates",
        type=int,
        default=None,
        help="Optional smoke-test limit per region.",
    )
    p.add_argument(
        "--max-seeds",
        type=int,
        default=None,
        help="Optional smoke-test limit per region/date.",
    )
    p.add_argument(
        "--verbose-model",
        action="store_true",
        help="Enable verbose model output from fit_forecast.",
    )
    return p.parse_args()


def find_best_json(optuna_dir: Path, region: str) -> Path:
    """
    Find the completed 12-date/5-seed best JSON for one region.

    Prefer the canonical optimizer-generated name:
        esn_<region>_12dates_5seeds_best.json
    """
    exact = optuna_dir / f"esn_{region}_12dates_5seeds_best.json"
    if exact.exists():
        return exact

    matches = sorted(
        p for p in optuna_dir.glob(f"*{region}*best.json")
        if "12dates" in p.name and "5seeds" in p.name
    )

    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"No 12-date/5-seed best JSON found for {region} in:\n"
            f"  {optuna_dir}\n"
            f"Expected something like:\n"
            f"  esn_{region}_12dates_5seeds_best.json"
        )

    raise RuntimeError(
        f"Multiple candidate best JSON files found for {region}:\n"
        + "\n".join(f"  {p}" for p in matches)
    )


def load_best_study(path: Path, expected_region: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))

    if payload.get("region") != expected_region:
        raise ValueError(
            f"{path} says region={payload.get('region')!r}, "
            f"expected {expected_region!r}."
        )

    for key in ("best_params", "experiment"):
        if key not in payload:
            raise KeyError(f"Missing {key!r} in {path}")

    experiment = payload["experiment"]
    dates = list(experiment.get("dates", []))
    seeds = [int(s) for s in experiment.get("seeds", [])]

    if not dates:
        raise ValueError(f"No experiment dates recorded in {path}")
    if not seeds:
        raise ValueError(f"No experiment seeds recorded in {path}")

    return payload


def json_safe_metrics(metrics: dict, var_names: list[str]) -> dict:
    """
    Convert the ESN metric dictionary to a JSON-serializable form while
    retaining the same per-variable mapping used by run_single_reservoirpy.py.
    """
    out = dict(metrics)

    for key in (
        "nrmse_by_var",
        "rmse_by_var",
        "rmse_by_lead_by_var",
        "nrmse_by_lead_by_var",
    ):
        if key not in out:
            continue

        values = out[key]
        if hasattr(values, "values"):
            values = list(values.values())
        elif isinstance(values, dict):
            # fit_forecast currently returns integer-keyed dictionaries.
            values = list(values.values())
        else:
            values = list(values)

        mapped = {}
        for name, value in zip(var_names, values):
            arr = np.asarray(value)
            mapped[name] = (
                float(arr)
                if arr.ndim == 0
                else arr.astype(float).tolist()
            )
        out[key] = mapped

    for key, value in list(out.items()):
        if isinstance(value, np.generic):
            out[key] = value.item()
        elif isinstance(value, np.ndarray):
            out[key] = value.tolist()

    return out


def load_case(
    region: str,
    end_date: str,
    constants: dict,
    horizon: int,
):
    """
    Use exactly the same DataModule path as optimize_reservoirpy.py.
    """
    ds = DataModule(
        region=region,
        var_names=constants["var_names"],
        start_date=constants["start_date"],
        end_date=end_date,
        batch_size=32,
        n_rollout_weeks=horizon,
        use_clim_anom=constants.get("use_clim_anom", False),
        normalization_methods=constants["normalization_methods"],
        default_normalization=constants.get("default_normalization", "gridcell"),
    ).dataset

    # Dataset.X/Y are torch tensors [T, variable, node].
    # SpatialIndependentESN expects [T, node, variable].
    x = ds.X.permute(0, 2, 1).numpy()
    y = ds.Y.permute(0, 2, 1).numpy()

    if len(ds.time_vals) < horizon + 1:
        raise ValueError(
            f"{region} {end_date}: not enough time coordinates to identify "
            f"the forecast initialization."
        )

    forecast_dates = [
        str(np.datetime_as_string(d, unit="D"))
        for d in ds.time_vals[-horizon:]
    ]
    initialization_date = str(
        np.datetime_as_string(ds.time_vals[-horizon - 1], unit="D")
    )

    return ds, x, y, initialization_date, forecast_dates


def run_region(
    region: str,
    best_json: Path,
    config: dict,
    output_root: Path,
    *,
    chunk_nodes: int,
    overwrite: bool,
    max_dates: int | None,
    max_seeds: int | None,
    verbose_model: bool,
) -> None:
    study = load_best_study(best_json, region)
    constants = config["constants"]

    params = dict(study["best_params"])
    experiment = study["experiment"]

    dates = list(experiment["dates"])
    seeds = [int(s) for s in experiment["seeds"]]

    if max_dates is not None:
        dates = dates[:max_dates]
    if max_seeds is not None:
        seeds = seeds[:max_seeds]

    warmup = int(
        experiment.get("warmup", constants["n_warmup_weeks"])
    )
    horizon = int(
        experiment.get("horizon", constants["n_rollout_weeks"])
    )

    # IMPORTANT: preserve the ridge sampling settings from the actual
    # ReservoirPy optimization study, rather than silently taking newer
    # defaults from the GRC forecast config.
    ridge_n_sample_nodes = int(
        experiment.get(
            "ridge_n_sample_nodes",
            constants["ridge_n_sample_nodes"],
        )
    )
    ridge_sample_seed = int(
        experiment.get(
            "ridge_sample_seed",
            constants["ridge_sample_seed"],
        )
    )

    region_root = output_root / region
    region_root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "region": region,
        "source_best_json": str(best_json.resolve()),
        "study_name": study.get("study_name"),
        "best_trial": study.get("best_trial"),
        "optimization_best_score_spei3_nrmse": study.get(
            "best_score_spei3_nrmse"
        ),
        "best_params": params,
        "dates": dates,
        "seeds": seeds,
        "warmup": warmup,
        "horizon": horizon,
        "ridge_n_sample_nodes": ridge_n_sample_nodes,
        "ridge_sample_seed": ridge_sample_seed,
        "variables": list(constants["var_names"]),
        "note": (
            "Saved forecasts from the winning ReservoirPy configuration. "
            "Optimization best_score is retained only for provenance; paper "
            "metrics should be recomputed from the saved five-seed forecasts."
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (region_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 88, flush=True)
    print(f"Region: {region}", flush=True)
    print(f"Best JSON: {best_json}", flush=True)
    print(f"Dates: {len(dates)} | Seeds: {seeds}", flush=True)
    print(f"Output: {region_root}", flush=True)
    print("=" * 88, flush=True)

    for date_index, end_date in enumerate(dates, start=1):
        print(
            f"\n[{region}] loading case {date_index}/{len(dates)}: "
            f"end={end_date}",
            flush=True,
        )

        ds, x, y, initialization_date, forecast_dates = load_case(
            region=region,
            end_date=end_date,
            constants=constants,
            horizon=horizon,
        )

        try:
            print(
                f"[{region}] initialization={initialization_date}; "
                f"targets={forecast_dates[0]}..{forecast_dates[-1]}",
                flush=True,
            )

            for seed_index, seed in enumerate(seeds, start=1):
                out_dir = region_root / end_date / f"seed_{seed}"
                npz_path = out_dir / "forecast_normalized.npz"
                metrics_path = out_dir / "metrics.json"

                if npz_path.exists() and not overwrite:
                    print(
                        f"  seed {seed} ({seed_index}/{len(seeds)}): "
                        f"exists -> skipping",
                        flush=True,
                    )
                    continue

                out_dir.mkdir(parents=True, exist_ok=True)

                conf = ESNConfig(
                    units=int(params["units"]),
                    sr=float(params["sr"]),
                    lr=float(params["lr"]),
                    rc_connectivity=float(params["rc_connectivity"]),
                    input_connectivity=float(params["input_connectivity"]),
                    input_scaling=float(params["input_scaling"]),
                    ridge=float(params["ridge"]),
                    warmup=warmup,
                    horizon=horizon,
                    ridge_n_sample_nodes=ridge_n_sample_nodes,
                    ridge_sample_seed=ridge_sample_seed,
                    seed=int(seed),
                    chunk_nodes=int(chunk_nodes),
                )

                print(
                    f"  seed {seed} ({seed_index}/{len(seeds)}): running...",
                    flush=True,
                )

                model = SpatialIndependentESN(conf)
                result = model.fit_forecast(
                    x,
                    y,
                    verbose=verbose_model,
                )

                metrics = json_safe_metrics(
                    result["metrics"],
                    list(constants["var_names"]),
                )

                metadata = {
                    "region": region,
                    "end_date": end_date,
                    "forecast_initialization_date": initialization_date,
                    "forecast_dates": forecast_dates,
                    "variables": list(constants["var_names"]),
                    "seed": int(seed),
                    "hparams": asdict(conf),
                    "source_best_json": str(best_json.resolve()),
                    "study_name": study.get("study_name"),
                    "best_trial": study.get("best_trial"),
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "metrics": metrics,
                }

                np.savez_compressed(
                    npz_path,
                    predictions=np.asarray(result["predictions"]),
                    truth=np.asarray(result["truth"]),
                    valid_mask=np.asarray(ds.valid_mask_2d),
                    sampled_nodes=np.asarray(result["sampled_nodes"]),
                    dates=np.asarray(forecast_dates),
                    variables=np.asarray(constants["var_names"]),
                )

                metrics_path.write_text(
                    json.dumps(metadata, indent=2, allow_nan=True),
                    encoding="utf-8",
                )

                spei_score = metrics.get("nrmse_by_var", {}).get("SPEI3")
                if spei_score is None:
                    score_text = "SPEI3 nRMSE unavailable"
                else:
                    score_text = f"SPEI3 member nRMSE={spei_score:.5f}"

                print(
                    f"  seed {seed}: saved ({score_text}) -> {out_dir}",
                    flush=True,
                )

        finally:
            # Release the date dataset before loading the next one.
            del x, y, ds


def main() -> None:
    args = parse_args()

    if args.max_dates is not None and args.max_dates < 1:
        raise ValueError("--max-dates must be >= 1")
    if args.max_seeds is not None and args.max_seeds < 1:
        raise ValueError("--max-seeds must be >= 1")

    if not args.config.exists():
        raise FileNotFoundError(f"Config not found:\n{args.config}")
    if not args.optuna_dir.exists():
        raise FileNotFoundError(
            f"ReservoirPy Optuna directory not found:\n{args.optuna_dir}"
        )

    with args.config.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    args.output_root.mkdir(parents=True, exist_ok=True)

    print(f"Repository root: {ROOT}", flush=True)
    print(f"Config:          {args.config}", flush=True)
    print(f"Optuna results:  {args.optuna_dir}", flush=True)
    print(f"Forecast output: {args.output_root}", flush=True)
    print(f"Regions:         {', '.join(args.regions)}", flush=True)

    for region in args.regions:
        best_json = find_best_json(args.optuna_dir, region)
        run_region(
            region=region,
            best_json=best_json,
            config=config,
            
            output_root=args.output_root,
            chunk_nodes=args.chunk_nodes,
            overwrite=args.overwrite,
            max_dates=args.max_dates,
            max_seeds=args.max_seeds,
            verbose_model=args.verbose_model,
        )

    print("\nAll requested ReservoirPy baseline forecasts complete.", flush=True)


if __name__ == "__main__":
    main()

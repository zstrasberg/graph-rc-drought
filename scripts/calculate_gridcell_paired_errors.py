#!/usr/bin/env python3
"""Build paired grid-cell squared-error datasets for Figure 4.

This script owns only the upstream data preparation needed by the final
Figure 4 significance script. For each region it:

1. calculates squared error for the five-seed ensemble-mean GRC forecast;
2. loads the corresponding damped-persistence squared-error cases;
3. aligns each GRC forecast start with the nearest DP initialization date;
4. saves one paired NetCDF containing GRC error, DP error, and DP-GRC error.

The downstream Figure 4 script is responsible for paired tests, BH-FDR
correction, counting significant forecast weeks, and plotting.

Run from the repository root, for example:

    python scripts/calculate_gridcell_paired_errors.py \
        --forecast-root /path/to/forecasts_experiment11_final_for_paper

By default, damped-persistence inputs are read from the unified baseline tree:

    results/persistence_baselines/damped/

and paired outputs are written to:

    results/gridcell_significance/
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import FINAL_GRC_FORECAST_ROOT, RESULTS_ROOT, result_input_path

REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

SEASON_NAME_MAP = {
    1: "jan01",
    4: "apr01",
    7: "jul01",
    10: "oct01",
}

VARIABLE = "SPEI3"
N_LAGS = 13
MAX_MATCH_DAYS = 14

DEFAULT_DP_ROOT = result_input_path("persistence_baselines", "damped")
DEFAULT_OUTPUT_DIR = RESULTS_ROOT / "gridcell_significance"


def open_nc(path: Path) -> xr.Dataset:
    """Open NetCDF with h5netcdf to avoid netCDF4 backend issues on Hopper."""
    return xr.open_dataset(path, engine="h5netcdf", cache=False)


def to_datetime_index(values) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(values))


def resolve_forecast_root(user_root: Path | None) -> Path:
    """Resolve the final GRC forecast root without baking a personal path into code."""
    candidates: list[Path] = []

    if user_root is not None:
        candidates.append(user_root)

    env_root = os.environ.get("GRC_FORECAST_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    candidates.append(FINAL_GRC_FORECAST_ROOT)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    tried = "\n".join(f"  {p}" for p in candidates)
    raise FileNotFoundError(
        "Could not locate forecasts_experiment11_final_for_paper.\n"
        "Pass --forecast-root or set GRC_FORECAST_ROOT. Tried:\n"
        f"{tried}"
    )


def get_grc_paths(forecast_root: Path, region: str) -> tuple[Path, Path]:
    region_dir = forecast_root / region
    fcst_path = region_dir / "ensemble_mean" / "forecasts_norm.nc"
    gt_path = region_dir / "raw_norm.nc"

    for path in (fcst_path, gt_path):
        if not path.exists():
            raise FileNotFoundError(path)

    return fcst_path, gt_path


def get_dp_squared_error_file(
    dp_root: Path,
    region: str,
    season_name: str,
    variable: str,
) -> Path:
    return (
        dp_root
        / region
        / variable
        / "generic_all_seasons_average"
        / f"generic_{season_name}_start"
        / f"{region}_{variable}_generic_{season_name}_start_squared_error_by_end_date.nc"
    )


def build_grc_squared_error_ds(
    *,
    forecast_root: Path,
    region: str,
    variable: str = VARIABLE,
    n_lags: int = N_LAGS,
) -> xr.Dataset:
    """Calculate grid-cell squared errors for the ensemble-mean GRC forecast.

    This preserves the original Figure 4 convention: forecasts and ground truth
    are both taken from the normalized final forecast products. Lead week 1 is
    the first finite autonomous forecast time in each forecast case.
    """
    fcst_path, gt_path = get_grc_paths(forecast_root, region)

    print(f"\nBuilding GRC squared errors for {region}")
    print(f"  Forecast:     {fcst_path}")
    print(f"  Ground truth: {gt_path}")

    ds_fcst = open_nc(fcst_path)
    ds_gt = open_nc(gt_path)

    try:
        if variable not in ds_fcst:
            raise KeyError(f"{variable!r} missing from {fcst_path}")
        if variable not in ds_gt:
            raise KeyError(f"{variable!r} missing from {gt_path}")
        if "forecast_start_date" not in ds_fcst.dims:
            raise KeyError("forecast_start_date missing from ensemble forecast")
        if "time" not in ds_fcst[variable].dims:
            raise KeyError("time missing from ensemble forecast variable")

        var_fcst = ds_fcst[variable]
        var_gt = ds_gt[variable]
        f_dates = pd.DatetimeIndex(ds_fcst["forecast_start_date"].values)

        ny = ds_gt.sizes["y"]
        nx = ds_gt.sizes["x"]
        n_forecasts = len(f_dates)

        se = np.full(
            (n_forecasts, n_lags, ny, nx),
            np.nan,
            dtype=np.float32,
        )
        used_valid_times = np.full(
            (n_forecasts, n_lags),
            np.datetime64("NaT"),
            dtype="datetime64[ns]",
        )

        spatial_dims = [d for d in ("y", "x") if d in var_fcst.dims]

        for i, f_date in enumerate(f_dates):
            one_fcst = var_fcst.isel(forecast_start_date=i)

            finite_by_time = np.isfinite(one_fcst).any(dim=spatial_dims).values
            valid_time_indices = np.flatnonzero(finite_by_time)

            if len(valid_time_indices) < n_lags:
                print(
                    f"WARNING: {region} {f_date:%Y-%m-%d} has only "
                    f"{len(valid_time_indices)} finite forecast times."
                )

            use_time_indices = valid_time_indices[:n_lags]

            # Preserve the original index-based forecast-case alignment, but
            # validate that the ground-truth case label agrees when available.
            if "forecast_start_date" in var_gt.dims:
                if i >= var_gt.sizes["forecast_start_date"]:
                    raise IndexError(
                        f"Ground-truth forecast_start_date is shorter than forecast array for {region}."
                    )
                gt_one = var_gt.isel(forecast_start_date=i)
                gt_label = pd.Timestamp(ds_gt["forecast_start_date"].values[i])
                if abs((gt_label - f_date).days) > 1:
                    raise ValueError(
                        f"Forecast/ground-truth case mismatch for {region}: "
                        f"{f_date:%Y-%m-%d} vs {gt_label:%Y-%m-%d}."
                    )
            else:
                gt_one = var_gt

            for j, time_idx in enumerate(use_time_indices):
                vt = pd.Timestamp(one_fcst["time"].values[time_idx])
                used_valid_times[i, j] = vt.to_datetime64()

                fc = one_fcst.isel(time=time_idx)
                gt = gt_one.sel(time=vt, method="nearest")

                fc_vals = np.asarray(fc.values)
                gt_vals = np.asarray(gt.values)
                valid = np.isfinite(fc_vals) & np.isfinite(gt_vals)

                if not valid.any():
                    continue

                out = np.full((ny, nx), np.nan, dtype=np.float32)
                out[valid] = ((fc_vals[valid] - gt_vals[valid]) ** 2).astype(np.float32)
                se[i, j] = out

        n_finite = int(np.isfinite(se).sum())
        if n_finite == 0:
            raise RuntimeError(f"Built all-NaN GRC squared-error array for {region}.")

        print(
            f"  GRC finite squared errors: {n_finite:,} / {se.size:,} "
            f"({100.0 * n_finite / se.size:.2f}%)"
        )

        coords: dict = {
            "forecast_start_date": ds_fcst["forecast_start_date"],
            "lag": np.arange(1, n_lags + 1, dtype=np.int64),
            "forecast_week": ("lag", np.arange(1, n_lags + 1, dtype=np.int64)),
            "valid_time": (("forecast_start_date", "lag"), used_valid_times),
            "y": ds_gt["y"],
            "x": ds_gt["x"],
        }

        for coord_name in ("lat", "lon", "latitude", "longitude"):
            if coord_name in ds_gt.coords:
                coords[coord_name] = ds_gt[coord_name]
            elif coord_name in ds_gt:
                coords[coord_name] = ds_gt[coord_name]

        return xr.Dataset(
            {
                f"{variable}_grc_squared_error": (
                    ("forecast_start_date", "lag", "y", "x"),
                    se,
                )
            },
            coords=coords,
            attrs={
                "region": region,
                "variable": variable,
                "forecast_source": str(fcst_path),
                "ground_truth_source": str(gt_path),
                "grc_definition": "five-seed ensemble-mean normalized forecast squared error",
            },
        )

    finally:
        ds_fcst.close()
        ds_gt.close()


def build_aligned_paired_squared_error_ds(
    *,
    forecast_root: Path,
    dp_root: Path,
    region: str,
    variable: str = VARIABLE,
    n_lags: int = N_LAGS,
    max_match_days: int = MAX_MATCH_DAYS,
) -> xr.Dataset:
    """Align ensemble-mean GRC and damped-persistence squared errors."""
    grc_ds = build_grc_squared_error_ds(
        forecast_root=forecast_root,
        region=region,
        variable=variable,
        n_lags=n_lags,
    )

    try:
        f_dates = to_datetime_index(grc_ds["forecast_start_date"].values)
        model_se = grc_ds[f"{variable}_grc_squared_error"].values

        dp_se = np.full_like(model_se, np.nan, dtype=np.float32)
        matched_init_dates = np.full(
            len(f_dates), np.datetime64("NaT"), dtype="datetime64[ns]"
        )
        matched_dp_end_dates = np.full(
            len(f_dates), np.datetime64("NaT"), dtype="datetime64[ns]"
        )
        matched_dp_season = np.full(len(f_dates), "", dtype="U8")

        dp_ds_by_month: dict[int, xr.Dataset] = {}
        try:
            for month, season_name in SEASON_NAME_MAP.items():
                dp_path = get_dp_squared_error_file(
                    dp_root, region, season_name, variable
                )
                if not dp_path.exists():
                    raise FileNotFoundError(
                        f"Expected unified DP squared-error file not found:\n{dp_path}\n"
                        "Run scripts/run_persistence_model.py with --persistence-type damped first."
                    )
                print(f"  DP {season_name}: {dp_path}")
                dp_ds_by_month[month] = open_nc(dp_path)

            for i, f_date in enumerate(f_dates):
                month = f_date.month
                if month not in dp_ds_by_month:
                    print(
                        f"WARNING: unsupported forecast-start month {month} for "
                        f"{region} {f_date:%Y-%m-%d}; leaving DP as NaN."
                    )
                    continue

                season_name = SEASON_NAME_MAP[month]
                dp_ds = dp_ds_by_month[month]

                if "init_date" not in dp_ds.coords:
                    raise KeyError(
                        f"init_date missing from DP dataset for {region} / {season_name}."
                    )

                init_dates = to_datetime_index(dp_ds["init_date"].values)
                day_diff = np.abs((init_dates - f_date).days)
                nearest_idx = int(np.argmin(day_diff))
                nearest_days = int(day_diff[nearest_idx])

                if nearest_days > max_match_days:
                    print(
                        f"WARNING: {region} GRC start {f_date:%Y-%m-%d} matched "
                        f"to DP init {init_dates[nearest_idx]:%Y-%m-%d} "
                        f"({nearest_days} days apart); leaving DP as NaN."
                    )
                    continue

                candidate_vars = [
                    f"{variable}_squared_error",
                    f"{variable}_damped_persistence_squared_error",
                ]
                dp_var = next((v for v in candidate_vars if v in dp_ds), None)
                if dp_var is None:
                    raise KeyError(
                        f"No DP squared-error variable found in {region}/{season_name}. "
                        f"Tried {candidate_vars}; available={list(dp_ds.data_vars)}"
                    )

                dp_curve_da = dp_ds[dp_var].isel(end_date=nearest_idx)
                dp_curve_da = dp_curve_da.sel(lag=slice(1, n_lags))

                missing_dims = [d for d in ("lag", "y", "x") if d not in dp_curve_da.dims]
                if missing_dims:
                    raise ValueError(
                        f"DP curve missing dimensions {missing_dims}; dims={dp_curve_da.dims}"
                    )

                dp_curve_da = dp_curve_da.transpose("lag", "y", "x")

                # Explicit coordinate alignment protects against accidental grid-order changes.
                dp_curve_da = dp_curve_da.reindex(
                    y=grc_ds["y"],
                    x=grc_ds["x"],
                )
                dp_curve = dp_curve_da.values.astype(np.float32)

                if dp_curve.shape != dp_se[i].shape:
                    raise ValueError(
                        f"DP/GRC shape mismatch for {region}, {season_name}, "
                        f"{f_date:%Y-%m-%d}: {dp_curve.shape} vs {dp_se[i].shape}"
                    )

                if not np.isfinite(dp_curve).any():
                    print(
                        f"WARNING: matched DP curve is all NaN for {region} "
                        f"{f_date:%Y-%m-%d}; leaving DP as NaN."
                    )
                    continue

                dp_se[i] = dp_curve
                matched_init_dates[i] = init_dates[nearest_idx].to_datetime64()
                matched_dp_season[i] = season_name

                if "end_date" in dp_ds.coords:
                    end_dates = to_datetime_index(dp_ds["end_date"].values)
                    matched_dp_end_dates[i] = end_dates[nearest_idx].to_datetime64()

        finally:
            for ds in dp_ds_by_month.values():
                ds.close()

        pair_valid = np.isfinite(model_se) & np.isfinite(dp_se)
        n_grc = int(np.isfinite(model_se).sum())
        n_dp = int(np.isfinite(dp_se).sum())
        n_pair = int(pair_valid.sum())
        n_total = int(model_se.size)

        print(
            "  Paired finite values:\n"
            f"    GRC:  {n_grc:,} / {n_total:,} ({100*n_grc/n_total:.2f}%)\n"
            f"    DP:   {n_dp:,} / {n_total:,} ({100*n_dp/n_total:.2f}%)\n"
            f"    Pair: {n_pair:,} / {n_total:,} ({100*n_pair/n_total:.2f}%)"
        )

        if n_pair == 0:
            raise RuntimeError(f"No overlapping finite GRC/DP errors for {region}.")

        difference = dp_se - model_se

        out = xr.Dataset(
            {
                f"{variable}_grc_squared_error": grc_ds[f"{variable}_grc_squared_error"],
                f"{variable}_dp_squared_error": (
                    ("forecast_start_date", "lag", "y", "x"),
                    dp_se,
                ),
                f"{variable}_squared_error_difference": (
                    ("forecast_start_date", "lag", "y", "x"),
                    difference.astype(np.float32),
                ),
            },
            coords=grc_ds.coords,
        )

        out = out.assign_coords(
            matched_dp_init_date=("forecast_start_date", matched_init_dates),
            matched_dp_end_date=("forecast_start_date", matched_dp_end_dates),
            matched_dp_season=("forecast_start_date", matched_dp_season),
        )

        out[f"{variable}_squared_error_difference"].attrs["description"] = (
            "Paired squared-error difference: damped persistence minus "
            "five-seed ensemble-mean GRC. Positive values mean GRC has lower error."
        )
        out.attrs.update(
            {
                "region": region,
                "variable": variable,
                "n_lags": n_lags,
                "max_match_days": max_match_days,
                "difference_definition": "DP squared error - ensemble-mean GRC squared error",
                "dp_root": str(dp_root),
                "forecast_root": str(forecast_root),
            }
        )
        return out

    finally:
        grc_ds.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create aligned GRC/DP grid-cell squared-error files for Figure 4."
    )
    parser.add_argument(
        "--forecast-root",
        type=Path,
        default=None,
        help=(
            "Path to forecasts_experiment11_final_for_paper. If omitted, "
            "GRC_FORECAST_ROOT is used, then a repo-local forecast directory is tried."
        ),
    )
    parser.add_argument(
        "--dp-root",
        type=Path,
        default=DEFAULT_DP_ROOT,
        help="Root of unified damped-persistence outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for paired squared-error NetCDF files.",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        choices=REGIONS,
        default=REGIONS,
        help="Regions to process (default: all five).",
    )
    parser.add_argument("--variable", default=VARIABLE)
    parser.add_argument("--n-lags", type=int, default=N_LAGS)
    parser.add_argument("--max-match-days", type=int, default=MAX_MATCH_DAYS)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite paired files that already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forecast_root = resolve_forecast_root(args.forecast_root)
    dp_root = args.dp_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repository:    {REPO_ROOT}")
    print(f"Forecast root: {forecast_root}")
    print(f"DP root:       {dp_root}")
    print(f"Output dir:    {output_dir}")

    for region in args.regions:
        out_path = output_dir / f"{region}_{args.variable}_paired_squared_error.nc"

        if out_path.exists() and not args.overwrite:
            print(f"\nSkipping existing file: {out_path}")
            continue

        paired = build_aligned_paired_squared_error_ds(
            forecast_root=forecast_root,
            dp_root=dp_root,
            region=region,
            variable=args.variable,
            n_lags=args.n_lags,
            max_match_days=args.max_match_days,
        )
        try:
            encoding = {
                name: {"zlib": True, "complevel": 4}
                for name in paired.data_vars
                if paired[name].dtype.kind in "fiu"
            }
            paired.to_netcdf(out_path, engine="h5netcdf", encoding=encoding)
            print(f"Saved: {out_path}")
        finally:
            paired.close()

    print("Done.")


if __name__ == "__main__":
    main()

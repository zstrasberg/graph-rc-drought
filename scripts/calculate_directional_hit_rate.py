#!/usr/bin/env python3
"""
Create the directional-skill products used by paper Figure 7.

This is the canonical post-processing producer for the final-paper GRC
hindcasts. It evaluates the saved five-seed ENSEMBLE-MEAN GRC forecast against
damped persistence using the same observed initialization field and the same
13 valid forecast dates.

Outputs per region
------------------
<forecast-root>/directional_hit_rate/<region>/
    <region>_SPEI3_directional_skill_by_forecast_and_lag.nc
    <region>_SPEI3_directional_skill_by_forecast_and_lag.csv
    <region>_SPEI3_directional_skill_summary_by_group_and_lag.csv
    <region>_SPEI3_directional_skill_gridcell_by_forecast_and_lag.nc

Scientific conventions are intentionally unchanged from the original producer:
  * 13 forecast weeks
  * initialization = observed weekly timestep immediately before forecast week 1
  * binary directional classes only
  * -1 = drying (delta < 0), +1 = wetting (delta >= 0)
  * damped persistence uses season-conditioned ACF fields
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.persistence_model.persistence_model import AnchorDate, PersistenceModel
from src.paths import DATA_ROOT, FINAL_GRC_FORECAST_ROOT


DEFAULT_REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

DEFAULT_FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT

DEFAULT_DATA_ROOT = DATA_ROOT / "regions"

SEASON_LABELS = {
    1: "Jan Forecast Starts",
    4: "Apr Forecast Starts",
    7: "Jul Forecast Starts",
    10: "Oct Forecast Starts",
}


def open_nc(path: Path) -> xr.Dataset:
    return xr.open_dataset(path, engine="h5netcdf", cache=False)


def get_default_anchors() -> list[AnchorDate]:
    return [
        AnchorDate("jan01", 1, 1),
        AnchorDate("apr01", 4, 1),
        AnchorDate("jul01", 7, 1),
        AnchorDate("oct01", 10, 1),
    ]


def classify_delta(delta: xr.DataArray) -> xr.DataArray:
    """
    Binary directional class used in the final paper:
      -1 = drying  (delta < 0)
      +1 = wetting (delta >= 0)

    Exact zero is classified as wetting, matching calculate_ensemble_errors.py.
    """
    return xr.where(delta >= 0, 1, -1).astype(np.int8)


def infer_spatial_dims(
    da: xr.DataArray,
    forecast_dim: str,
    time_dim: str,
) -> tuple[str, ...]:
    dims = tuple(
        d for d in da.dims
        if d not in {forecast_dim, time_dim}
    )
    if not dims:
        raise ValueError(f"Could not infer spatial dimensions from {da.dims}.")
    return dims


def valid_forecast_time_indices(
    forecast_da: xr.DataArray,
    spatial_dims: tuple[str, ...],
    n_lags: int,
) -> np.ndarray:
    finite = np.isfinite(forecast_da).any(dim=list(spatial_dims)).values
    idx = np.flatnonzero(finite)
    if len(idx) < n_lags:
        raise ValueError(
            f"Found only {len(idx)} valid forecast timesteps; need {n_lags}."
        )
    return idx[:n_lags]


def previous_weekly_source_time(
    source_times: pd.DatetimeIndex,
    first_forecast_time: pd.Timestamp,
) -> pd.Timestamp:
    i = source_times.get_indexer([first_forecast_time], method=None)[0]
    if i < 0:
        raise KeyError(
            f"First forecast time {first_forecast_time:%Y-%m-%d} does not "
            "exactly exist in the processed source dataset."
        )
    if i == 0:
        raise ValueError("Cannot derive initialization before first source timestep.")
    return source_times[i - 1]


def require_same_times(
    grc_times: pd.DatetimeIndex,
    dp_times: pd.DatetimeIndex,
    region: str,
    labeled_start: pd.Timestamp,
) -> None:
    if not grc_times.equals(dp_times):
        raise ValueError(
            f"{region} | forecast_start={labeled_start:%Y-%m-%d}: "
            "DP and GRC valid times differ.\n"
            f"GRC: {list(grc_times.strftime('%Y-%m-%d'))}\n"
            f"DP:  {list(dp_times.strftime('%Y-%m-%d'))}"
        )


def compressed_encoding(ds: xr.Dataset) -> dict:
    enc = {}
    for name, da in ds.data_vars.items():
        if np.issubdtype(da.dtype, np.floating):
            enc[name] = {"zlib": True, "complevel": 4, "dtype": "float32"}
        else:
            enc[name] = {"zlib": True, "complevel": 4}
    return enc


def calculate_region_directional_skill(
    *,
    region: str,
    forecast_root: Path,
    data_root: Path,
    output_root: Path,
    variable: str = "SPEI3",
    n_lags: int = 13,
    dp_buffer_days: int = 14,
    dp_min_samples: int = 10,
    clamp_dp_rho: bool = True,
) -> pd.DataFrame:
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1.")
    # IMPORTANT: final paper evaluation uses the saved five-seed ensemble mean.
    forecast_path = (
        forecast_root
        / region
        / "ensemble_mean"
        / "forecasts_no-norm.nc"
    )
    raw_path = (
        data_root
        / region
        / "processed"
        / f"{region}_weekly_19791007_20241006_8km.nc"
    )

    if not forecast_path.exists():
        raise FileNotFoundError(f"Missing ensemble-mean GRC forecast:\n{forecast_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing processed source data:\n{raw_path}")

    outdir = output_root / region
    outdir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 88)
    print(f"Region:          {region}")
    print(f"GRC ensemble:    {forecast_path}")
    print(f"Observed source: {raw_path}")
    print("Directional classes: binary drying (<0) / wetting (>=0)")
    print("=" * 88, flush=True)

    ds_fcst = open_nc(forecast_path)
    ds_raw = open_nc(raw_path)

    try:
        if variable not in ds_fcst or variable not in ds_raw:
            raise KeyError(
                f"{variable!r} missing from required dataset(s). "
                f"Forecast variables={list(ds_fcst.data_vars)}; "
                f"source variables={list(ds_raw.data_vars)}"
            )

        forecast_dim = "forecast_start_date"
        time_dim = "time"

        fcst_da = ds_fcst[variable]
        raw_da = ds_raw[variable]

        spatial_dims = infer_spatial_dims(fcst_da, forecast_dim, time_dim)
        raw_spatial_dims = tuple(d for d in raw_da.dims if d != time_dim)
        if set(spatial_dims) != set(raw_spatial_dims):
            raise ValueError(
                f"Spatial dims differ: forecast={spatial_dims}, raw={raw_spatial_dims}"
            )

        dp_model = PersistenceModel(
            ds=ds_raw,
            varname=variable,
            spatial_dims=spatial_dims,
            time_dim=time_dim,
            max_lag=n_lags,
            buffer_days=dp_buffer_days,
            min_samples=dp_min_samples,
            clamp_rho=clamp_dp_rho,
            persistence_type="damped",
        )
        print("Computing season-conditioned damped-persistence ACF fields...", flush=True)
        dp_model.fit_acfs(get_default_anchors())

        starts = pd.DatetimeIndex(ds_fcst[forecast_dim].values)
        raw_times = pd.DatetimeIndex(ds_raw[time_dim].values)
        n_forecasts = len(starts)

        case_shape = (n_forecasts, n_lags)
        grc_hit_count = np.zeros(case_shape, dtype=np.int64)
        dp_hit_count = np.zeros(case_shape, dtype=np.int64)
        valid_count = np.zeros(case_shape, dtype=np.int64)
        observed_drying_count = np.zeros(case_shape, dtype=np.int64)
        observed_stable_count = np.zeros(case_shape, dtype=np.int64)
        observed_wetting_count = np.zeros(case_shape, dtype=np.int64)

        init_dates = np.full(n_forecasts, np.datetime64("NaT"), dtype="datetime64[ns]")
        first_valid_times = np.full(
            n_forecasts, np.datetime64("NaT"), dtype="datetime64[ns]"
        )
        anchors_used = np.full(n_forecasts, "", dtype=object)

        spatial_shape = tuple(fcst_da.sizes[d] for d in spatial_dims)
        grid_shape = (n_forecasts, n_lags, *spatial_shape)

        grc_hit_grid = np.full(grid_shape, -1, dtype=np.int8)
        dp_hit_grid = np.full(grid_shape, -1, dtype=np.int8)
        valid_grid = np.zeros(grid_shape, dtype=np.int8)
        observed_class_grid = np.full(grid_shape, 127, dtype=np.int8)
        grc_class_grid = np.full(grid_shape, 127, dtype=np.int8)
        dp_class_grid = np.full(grid_shape, 127, dtype=np.int8)
        valid_time_values = np.full(
            (n_forecasts, n_lags),
            np.datetime64("NaT"),
            dtype="datetime64[ns]",
        )

        for forecast_idx, labeled_start in enumerate(starts):
            full_case = fcst_da.isel({forecast_dim: forecast_idx})
            time_idx = valid_forecast_time_indices(
                full_case, spatial_dims, n_lags
            )
            grc_case = full_case.isel({time_dim: time_idx})
            grc_times = pd.DatetimeIndex(grc_case[time_dim].values)

            first_valid = grc_times[0]
            init_time = previous_weekly_source_time(raw_times, first_valid)

            observed_init = raw_da.sel({time_dim: init_time})
            observed_target = raw_da.sel({time_dim: grc_times})

            dp_out = dp_model.forecast_one_from_start(forecast_start=init_time)
            dp_forecast = dp_out["forecast"].sel(lag=slice(1, n_lags))
            dp_times = pd.DatetimeIndex(dp_forecast["valid_time"].values)

            require_same_times(
                grc_times, dp_times, region, pd.Timestamp(labeled_start)
            )

            lag_coord = np.arange(n_lags, dtype=np.int64)
            observed_target = (
                observed_target.rename({time_dim: "lag"})
                .assign_coords(lag=lag_coord)
            )
            grc_target = (
                grc_case.rename({time_dim: "lag"})
                .assign_coords(lag=lag_coord)
            )
            dp_target = dp_forecast.assign_coords(lag=lag_coord)

            observed_delta = observed_target - observed_init
            grc_delta = grc_target - observed_init
            dp_delta = dp_target - observed_init

            observed_class = classify_delta(observed_delta)
            grc_class = classify_delta(grc_delta)
            dp_class = classify_delta(dp_delta)

            valid = (
                np.isfinite(observed_delta)
                & np.isfinite(grc_delta)
                & np.isfinite(dp_delta)
            )
            grc_hit = (grc_class == observed_class) & valid
            dp_hit = (dp_class == observed_class) & valid

            valid_count[forecast_idx] = (
                valid.sum(dim=list(spatial_dims)).values.astype(np.int64)
            )
            grc_hit_count[forecast_idx] = (
                grc_hit.sum(dim=list(spatial_dims)).values.astype(np.int64)
            )
            dp_hit_count[forecast_idx] = (
                dp_hit.sum(dim=list(spatial_dims)).values.astype(np.int64)
            )

            observed_drying_count[forecast_idx] = (
                ((observed_class == -1) & valid)
                .sum(dim=list(spatial_dims))
                .values.astype(np.int64)
            )
            # Retained only for backward-compatible output schema.
            # Binary classification has no stable class.
            observed_stable_count[forecast_idx] = 0
            observed_wetting_count[forecast_idx] = (
                ((observed_class == 1) & valid)
                .sum(dim=list(spatial_dims))
                .values.astype(np.int64)
            )

            observed_class_grid[forecast_idx] = observed_class.values.astype(np.int8)
            grc_class_grid[forecast_idx] = grc_class.values.astype(np.int8)
            dp_class_grid[forecast_idx] = dp_class.values.astype(np.int8)
            valid_grid[forecast_idx] = valid.values.astype(np.int8)
            grc_hit_grid[forecast_idx] = xr.where(
                valid, grc_hit.astype(np.int8), -1
            ).values.astype(np.int8)
            dp_hit_grid[forecast_idx] = xr.where(
                valid, dp_hit.astype(np.int8), -1
            ).values.astype(np.int8)

            valid_time_values[forecast_idx] = grc_times.values.astype("datetime64[ns]")
            init_dates[forecast_idx] = init_time.to_datetime64()
            first_valid_times[forecast_idx] = first_valid.to_datetime64()
            anchors_used[forecast_idx] = str(dp_out["anchor_label"].values)

            print(
                f"{forecast_idx + 1:>3}/{n_forecasts} | "
                f"label={pd.Timestamp(labeled_start):%Y-%m-%d} | "
                f"init={init_time:%Y-%m-%d} | "
                f"week1={first_valid:%Y-%m-%d} | "
                f"anchor={anchors_used[forecast_idx]}",
                flush=True,
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            grc_hit_rate = grc_hit_count / valid_count
            dp_hit_rate = dp_hit_count / valid_count

        result_ds = xr.Dataset(
            data_vars={
                f"{variable}_grc_directional_hit_count": (
                    (forecast_dim, "lag"), grc_hit_count
                ),
                f"{variable}_dp_directional_hit_count": (
                    (forecast_dim, "lag"), dp_hit_count
                ),
                f"{variable}_directional_valid_count": (
                    (forecast_dim, "lag"), valid_count
                ),
                f"{variable}_grc_directional_hit_rate": (
                    (forecast_dim, "lag"), grc_hit_rate.astype(np.float32)
                ),
                f"{variable}_dp_directional_hit_rate": (
                    (forecast_dim, "lag"), dp_hit_rate.astype(np.float32)
                ),
                f"{variable}_observed_drying_count": (
                    (forecast_dim, "lag"), observed_drying_count
                ),
                f"{variable}_observed_stable_count": (
                    (forecast_dim, "lag"), observed_stable_count
                ),
                f"{variable}_observed_wetting_count": (
                    (forecast_dim, "lag"), observed_wetting_count
                ),
            },
            coords={
                forecast_dim: ds_fcst[forecast_dim],
                "lag": np.arange(n_lags, dtype=np.int64),
                "forecast_week": (
                    "lag", np.arange(1, n_lags + 1, dtype=np.int64)
                ),
                "init_date": (forecast_dim, init_dates),
                "first_valid_time": (forecast_dim, first_valid_times),
                "dp_anchor": (forecast_dim, anchors_used),
            },
            attrs={
                "title": "Directional skill: ensemble-mean GRC vs damped persistence",
                "variable": variable,
                "forecast_product": "five-seed pointwise ensemble mean",
                "direction_definition": "-1=drying for delta<0; +1=wetting for delta>=0",
                "grc_forecast_file": str(forecast_path),
                "raw_source_file": str(raw_path),
                "dp_buffer_days": int(dp_buffer_days),
                "dp_min_samples": int(dp_min_samples),
                "dp_clamp_rho": int(clamp_dp_rho),
            },
        )

        grid_dims = (forecast_dim, "lag", *spatial_dims)
        grid_coords = {
            forecast_dim: ds_fcst[forecast_dim],
            "lag": np.arange(n_lags, dtype=np.int64),
            "forecast_week": (
                "lag", np.arange(1, n_lags + 1, dtype=np.int64)
            ),
            "valid_time": ((forecast_dim, "lag"), valid_time_values),
            "init_date": (forecast_dim, init_dates),
            "first_valid_time": (forecast_dim, first_valid_times),
            "dp_anchor": (forecast_dim, anchors_used),
        }
        for dim in spatial_dims:
            grid_coords[dim] = ds_fcst[dim]

        grid_ds = xr.Dataset(
            data_vars={
                f"{variable}_grc_directional_hit": (grid_dims, grc_hit_grid),
                f"{variable}_dp_directional_hit": (grid_dims, dp_hit_grid),
                f"{variable}_directional_valid_cell": (grid_dims, valid_grid),
                f"{variable}_observed_direction_class": (
                    grid_dims, observed_class_grid
                ),
                f"{variable}_grc_direction_class": (grid_dims, grc_class_grid),
                f"{variable}_dp_direction_class": (grid_dims, dp_class_grid),
            },
            coords=grid_coords,
            attrs=result_ds.attrs,
        )

        case_df = result_ds.to_dataframe().reset_index()
        case_df["region"] = region
        case_df["forecast_start_date"] = pd.to_datetime(case_df[forecast_dim])
        case_df["init_date"] = pd.to_datetime(case_df["init_date"])
        case_df["first_valid_time"] = pd.to_datetime(case_df["first_valid_time"])
        case_df["forecast_start_month"] = case_df["forecast_start_date"].dt.month
        case_df["forecast_start_year"] = case_df["forecast_start_date"].dt.year
        case_df["forecast_group"] = (
            case_df["forecast_start_month"]
            .map(SEASON_LABELS)
            .fillna("Other Forecast Starts")
        )

        count_cols = [
            f"{variable}_grc_directional_hit_count",
            f"{variable}_dp_directional_hit_count",
            f"{variable}_directional_valid_count",
            f"{variable}_observed_drying_count",
            f"{variable}_observed_stable_count",
            f"{variable}_observed_wetting_count",
        ]

        overall = (
            case_df.groupby("forecast_week", as_index=False)[count_cols].sum()
        )
        overall["forecast_group"] = "Overall"

        seasonal = (
            case_df.groupby(
                ["forecast_group", "forecast_week"], as_index=False
            )[count_cols]
            .sum()
        )

        summary_df = pd.concat([overall, seasonal], ignore_index=True)
        summary_df["region"] = region
        summary_df["direction_definition"] = "binary: drying<0, wetting>=0"

        valid_col = f"{variable}_directional_valid_count"
        grc_col = f"{variable}_grc_directional_hit_count"
        dp_col = f"{variable}_dp_directional_hit_count"
        summary_df[f"{variable}_grc_directional_hit_rate"] = (
            summary_df[grc_col] / summary_df[valid_col]
        )
        summary_df[f"{variable}_dp_directional_hit_rate"] = (
            summary_df[dp_col] / summary_df[valid_col]
        )

        nc_path = (
            outdir / f"{region}_{variable}_directional_skill_by_forecast_and_lag.nc"
        )
        case_csv_path = (
            outdir / f"{region}_{variable}_directional_skill_by_forecast_and_lag.csv"
        )
        summary_csv_path = (
            outdir
            / f"{region}_{variable}_directional_skill_summary_by_group_and_lag.csv"
        )
        grid_path = (
            outdir
            / f"{region}_{variable}_directional_skill_gridcell_by_forecast_and_lag.nc"
        )

        result_ds.to_netcdf(
            nc_path,
            engine="h5netcdf",
            encoding=compressed_encoding(result_ds),
        )
        grid_ds.to_netcdf(
            grid_path,
            engine="h5netcdf",
            encoding=compressed_encoding(grid_ds),
        )
        case_df.to_csv(case_csv_path, index=False)
        summary_df.to_csv(summary_csv_path, index=False)

        print(f"Saved: {nc_path}")
        print(f"Saved: {grid_path}")
        print(f"Saved: {case_csv_path}")
        print(f"Saved: {summary_csv_path}")

        return summary_df

    finally:
        ds_fcst.close()
        ds_raw.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--regions", nargs="+", default=DEFAULT_REGIONS)
    p.add_argument(
        "--forecast-root",
        type=Path,
        default=DEFAULT_FORECAST_ROOT,
        help="Final-paper forecast root.",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Repository data/regions directory.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Default: <forecast-root>/directional_hit_rate",
    )
    p.add_argument("--variable", default="SPEI3")
    p.add_argument("--n-lags", type=int, default=13)
    p.add_argument("--dp-buffer-days", type=int, default=14)
    p.add_argument("--dp-min-samples", type=int, default=10)
    p.add_argument("--no-clamp-dp-rho", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_root = (
        args.output_root
        if args.output_root is not None
        else args.forecast_root / "directional_hit_rate"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for region in args.regions:
        summaries.append(
            calculate_region_directional_skill(
                region=region,
                forecast_root=args.forecast_root,
                data_root=args.data_root,
                output_root=output_root,
                variable=args.variable,
                n_lags=args.n_lags,
                dp_buffer_days=args.dp_buffer_days,
                dp_min_samples=args.dp_min_samples,
                clamp_dp_rho=not args.no_clamp_dp_rho,
            )
        )

    if summaries:
        combined = pd.concat(summaries, ignore_index=True)
        combined_path = (
            output_root
            / f"all_regions_{args.variable}_directional_skill_summary_by_group_and_lag.csv"
        )
        combined.to_csv(combined_path, index=False)
        print(f"\nSaved combined summary: {combined_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# Configuration
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_ROOT as PROJECT_DATA_ROOT, FINAL_GRC_FORECAST_ROOT, result_input_path

FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT
DATA_ROOT = PROJECT_DATA_ROOT / "regions"
DP_ROOT = result_input_path("persistence_baselines", "damped")

REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "smoky_hill",
    "puget_sound",
    "white_yampa",
]

FORECAST_FILE_NORM = "forecasts_norm.nc"
FORECAST_FILE_RAW = "forecasts_no-norm.nc"
RAW_NORM_FILE = "raw_norm.nc"

FORECAST_DIM = "forecast_start_date"
TIME_DIM = "time"
SPATIAL_DIMS = ("y", "x")

# None = analyze all common variables for RMSE.
VARIABLES = None

# Directional hit rate is intentionally SPEI3-only.
DIRECTIONAL_VARIABLE = "SPEI3"


# =============================================================================
# Discovery / validation
# =============================================================================

def discover_seed_dirs(region_dir: Path) -> list[Path]:
    seed_dirs = sorted(
        p for p in region_dir.glob("seed_*")
        if p.is_dir()
        and (p / FORECAST_FILE_NORM).exists()
        and (p / FORECAST_FILE_RAW).exists()
    )

    if not seed_dirs:
        raise FileNotFoundError(
            f"No seed_* directories containing both {FORECAST_FILE_NORM!r} "
            f"and {FORECAST_FILE_RAW!r} were found under {region_dir}"
        )

    return seed_dirs


def seed_value_from_dir(seed_dir: Path) -> int:
    try:
        return int(seed_dir.name.split("seed_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Could not parse seed from {seed_dir.name!r}") from exc


def validate_and_get_variables(
    ds_gt: xr.Dataset,
    member_datasets: list[xr.Dataset],
    requested_variables: list[str] | None,
) -> list[str]:
    common_vars = set(ds_gt.data_vars)

    for ds in member_datasets:
        common_vars &= set(ds.data_vars)

    common_vars -= {"latitude", "longitude", "lat", "lon"}

    if requested_variables is None:
        variables = sorted(common_vars)
    else:
        missing = [v for v in requested_variables if v not in common_vars]
        if missing:
            raise KeyError(
                "Requested variables are not present in ground truth and every "
                f"ensemble member: {missing}"
            )
        variables = list(requested_variables)

    if not variables:
        raise ValueError("No common forecast variables found.")

    return variables


def verify_forecast_coordinates(
    ds_gt: xr.Dataset,
    member_datasets: list[xr.Dataset],
    seed_dirs: list[Path],
) -> None:
    for dim in [FORECAST_DIM, TIME_DIM, *SPATIAL_DIMS]:
        if dim not in ds_gt.dims:
            raise ValueError(f"Ground truth is missing required dimension {dim!r}")

    for ds, seed_dir in zip(member_datasets, seed_dirs):
        for dim in [FORECAST_DIM, TIME_DIM, *SPATIAL_DIMS]:
            if dim not in ds.dims:
                raise ValueError(
                    f"{seed_dir.name}/{FORECAST_FILE_NORM} is missing dimension {dim!r}"
                )

        for coord in [FORECAST_DIM, *SPATIAL_DIMS]:
            if not np.array_equal(ds_gt[coord].values, ds[coord].values):
                raise ValueError(
                    f"Coordinate mismatch for {coord!r} between raw_norm.nc and "
                    f"{seed_dir.name}/{FORECAST_FILE_NORM}"
                )


# =============================================================================
# Shared forecast compaction for RMSE
# =============================================================================

def build_compact_member_and_gt_arrays(
    *,
    var: str,
    ds_gt: xr.Dataset,
    member_datasets: list[xr.Dataset],
    seed_values: list[int],
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Convert sparse calendar-time forecast layout into:
      ensemble_member x forecast_start_date x rollout_week x y x x
    """
    n_forecasts = ds_gt.sizes[FORECAST_DIM]
    ny = ds_gt.sizes[SPATIAL_DIMS[0]]
    nx = ds_gt.sizes[SPATIAL_DIMS[1]]

    first_member = member_datasets[0]
    valid_dates_by_forecast = []

    for forecast_idx in range(n_forecasts):
        fcst_i = first_member[var].isel({FORECAST_DIM: forecast_idx})
        gt_i = ds_gt[var].isel({FORECAST_DIM: forecast_idx})
        fcst_i, gt_i = xr.align(fcst_i, gt_i, join="inner")

        paired_available = (
            fcst_i.notnull().any(dim=SPATIAL_DIMS)
            & gt_i.notnull().any(dim=SPATIAL_DIMS)
        )

        valid_idx = np.flatnonzero(paired_available.values)
        valid_dates_by_forecast.append(fcst_i[TIME_DIM].values[valid_idx])

    max_rollout_weeks = max(len(v) for v in valid_dates_by_forecast)
    n_members = len(member_datasets)

    member_values = np.full(
        (n_members, n_forecasts, max_rollout_weeks, ny, nx),
        np.nan,
        dtype=np.float32,
    )
    gt_values = np.full(
        (n_forecasts, max_rollout_weeks, ny, nx),
        np.nan,
        dtype=np.float32,
    )
    valid_time_values = np.full(
        (n_forecasts, max_rollout_weeks),
        np.datetime64("NaT"),
        dtype="datetime64[ns]",
    )

    for forecast_idx, valid_dates in enumerate(valid_dates_by_forecast):
        n_valid = len(valid_dates)
        valid_time_values[forecast_idx, :n_valid] = valid_dates.astype("datetime64[ns]")

        gt_i = ds_gt[var].isel({FORECAST_DIM: forecast_idx}).reindex(
            {TIME_DIM: valid_dates}
        )
        gt_values[forecast_idx, :n_valid] = gt_i.values.astype(np.float32, copy=False)

        for member_idx, ds_member in enumerate(member_datasets):
            fcst_i = ds_member[var].isel({FORECAST_DIM: forecast_idx}).reindex(
                {TIME_DIM: valid_dates}
            )
            member_values[member_idx, forecast_idx, :n_valid] = (
                fcst_i.values.astype(np.float32, copy=False)
            )

    rollout_week = np.arange(1, max_rollout_weeks + 1, dtype=np.int64)

    member_preds = xr.DataArray(
        member_values,
        dims=("ensemble_member", FORECAST_DIM, "rollout_week", *SPATIAL_DIMS),
        coords={
            "ensemble_member": np.array(seed_values, dtype=np.int64),
            FORECAST_DIM: ds_gt[FORECAST_DIM].values,
            "rollout_week": rollout_week,
            SPATIAL_DIMS[0]: ds_gt[SPATIAL_DIMS[0]].values,
            SPATIAL_DIMS[1]: ds_gt[SPATIAL_DIMS[1]].values,
        },
        name="forecast",
    )

    gt_compact = xr.DataArray(
        gt_values,
        dims=(FORECAST_DIM, "rollout_week", *SPATIAL_DIMS),
        coords={
            FORECAST_DIM: ds_gt[FORECAST_DIM].values,
            "rollout_week": rollout_week,
            SPATIAL_DIMS[0]: ds_gt[SPATIAL_DIMS[0]].values,
            SPATIAL_DIMS[1]: ds_gt[SPATIAL_DIMS[1]].values,
        },
        name="ground_truth",
    )

    valid_time = xr.DataArray(
        valid_time_values,
        dims=(FORECAST_DIM, "rollout_week"),
        coords={
            FORECAST_DIM: ds_gt[FORECAST_DIM].values,
            "rollout_week": rollout_week,
        },
        name="valid_time",
    )

    return member_preds, gt_compact, valid_time


def warn_about_partial_member_missingness(
    member_preds: xr.DataArray,
    *,
    region: str,
    var: str,
) -> None:
    valid_count = member_preds.notnull().sum(dim="ensemble_member")
    n_members = member_preds.sizes["ensemble_member"]

    partial_missing = (valid_count > 0) & (valid_count < n_members)
    n_partial = int(partial_missing.sum().item())

    if n_partial > 0:
        warnings.warn(
            f"{region} | {var}: found {n_partial:,} points where only some of "
            f"the {n_members} ensemble members are valid. Ensemble mean/median "
            "will use skipna=True at those points.",
            RuntimeWarning,
        )


# =============================================================================
# RMSE
# =============================================================================

def calculate_spatial_rmse_fields(
    *,
    member_preds: xr.DataArray,
    gt: xr.DataArray,
) -> tuple[xr.Dataset, xr.Dataset]:
    member_rmse = np.sqrt(
        ((member_preds - gt) ** 2).mean(dim=FORECAST_DIM, skipna=True)
    ).astype(np.float32)

    member_ds = xr.Dataset({"member_RMSE": member_rmse})

    ensemble_mean_pred = member_preds.mean(dim="ensemble_member", skipna=True)
    ensemble_median_pred = member_preds.median(dim="ensemble_member", skipna=True)

    summary_ds = xr.Dataset(
        {
            "individual_mean_RMSE": member_rmse.mean(
                dim="ensemble_member", skipna=True
            ).astype(np.float32),
            "individual_std_RMSE": member_rmse.std(
                dim="ensemble_member", skipna=True, ddof=0
            ).astype(np.float32),
            "individual_range_RMSE": (
                member_rmse.max(dim="ensemble_member", skipna=True)
                - member_rmse.min(dim="ensemble_member", skipna=True)
            ).astype(np.float32),
            "ensemble_mean_RMSE": np.sqrt(
                ((ensemble_mean_pred - gt) ** 2).mean(
                    dim=FORECAST_DIM, skipna=True
                )
            ).astype(np.float32),
            "ensemble_median_RMSE": np.sqrt(
                ((ensemble_median_pred - gt) ** 2).mean(
                    dim=FORECAST_DIM, skipna=True
                )
            ).astype(np.float32),
        }
    )

    return member_ds, summary_ds


def calculate_forecast_start_rmse_summary(
    *,
    member_preds: xr.DataArray,
    gt: xr.DataArray,
    valid_time: xr.DataArray,
) -> xr.Dataset:
    member_rmse = np.sqrt(
        ((member_preds - gt) ** 2).mean(
            dim=list(SPATIAL_DIMS),
            skipna=True,
        )
    ).astype(np.float32)

    ensemble_mean_pred = member_preds.mean(dim="ensemble_member", skipna=True)
    ensemble_median_pred = member_preds.median(dim="ensemble_member", skipna=True)

    return xr.Dataset(
        {
            "member_RMSE": member_rmse,
            "individual_mean_RMSE": member_rmse.mean(
                dim="ensemble_member", skipna=True
            ).astype(np.float32),
            "individual_std_RMSE": member_rmse.std(
                dim="ensemble_member", skipna=True, ddof=0
            ).astype(np.float32),
            "individual_range_RMSE": (
                member_rmse.max(dim="ensemble_member", skipna=True)
                - member_rmse.min(dim="ensemble_member", skipna=True)
            ).astype(np.float32),
            "ensemble_mean_RMSE": np.sqrt(
                ((ensemble_mean_pred - gt) ** 2).mean(
                    dim=list(SPATIAL_DIMS), skipna=True
                )
            ).astype(np.float32),
            "ensemble_median_RMSE": np.sqrt(
                ((ensemble_median_pred - gt) ** 2).mean(
                    dim=list(SPATIAL_DIMS), skipna=True
                )
            ).astype(np.float32),
        },
        coords={"valid_time": valid_time},
    )


# =============================================================================
# Directional hit rate (SPEI3 only)
# =============================================================================

def classify_direction(delta: xr.DataArray) -> xr.DataArray:
    """
    Binary directional class:
      0 = drying  (delta < 0)
      1 = wetting (delta >= 0)

    Exact zero is intentionally classified as wetting.
    """
    return (delta >= 0).astype(np.int8)


def build_directional_arrays(
    *,
    region: str,
    raw_member_datasets: list[xr.Dataset],
    seed_values: list[int],
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Build unnormalized SPEI3 arrays for directional evaluation.

    Returns
    -------
    member_preds_raw
        ensemble_member x forecast_start_date x rollout_week x y x x
    observed_target
        forecast_start_date x rollout_week x y x x
    observed_init
        forecast_start_date x y x x
    valid_time
        forecast_start_date x rollout_week
    init_time
        forecast_start_date
    """
    raw_source_path = (
        DATA_ROOT
        / region
        / "processed"
        / f"{region}_weekly_19791007_20241006_8km.nc"
    )

    if not raw_source_path.exists():
        raise FileNotFoundError(f"Missing 8-km raw source: {raw_source_path}")

    ds_raw = xr.open_dataset(raw_source_path)

    try:
        raw_da = ds_raw[DIRECTIONAL_VARIABLE]
        first_member = raw_member_datasets[0][DIRECTIONAL_VARIABLE]

        forecast_starts = raw_member_datasets[0][FORECAST_DIM].values
        n_forecasts = len(forecast_starts)
        ny = first_member.sizes[SPATIAL_DIMS[0]]
        nx = first_member.sizes[SPATIAL_DIMS[1]]

        raw_times = pd.DatetimeIndex(ds_raw[TIME_DIM].values)

        valid_dates_by_forecast = []
        init_dates = []

        for forecast_idx in range(n_forecasts):
            case = first_member.isel({FORECAST_DIM: forecast_idx})
            available = case.notnull().any(dim=SPATIAL_DIMS)
            valid_indices = np.flatnonzero(available.values)
            valid_dates = pd.DatetimeIndex(case[TIME_DIM].values[valid_indices])

            if len(valid_dates) == 0:
                raise ValueError(
                    f"{region}: no valid {DIRECTIONAL_VARIABLE} forecast times "
                    f"for forecast index {forecast_idx}"
                )

            first_valid = valid_dates[0]
            raw_index = raw_times.get_indexer([first_valid], method=None)[0]

            if raw_index < 1:
                raise ValueError(
                    f"{region}: cannot determine initialization immediately before "
                    f"{first_valid:%Y-%m-%d}"
                )

            init_dates.append(raw_times[raw_index - 1])
            valid_dates_by_forecast.append(valid_dates)

        max_weeks = max(len(v) for v in valid_dates_by_forecast)
        n_members = len(raw_member_datasets)

        member_values = np.full(
            (n_members, n_forecasts, max_weeks, ny, nx),
            np.nan,
            dtype=np.float32,
        )
        observed_values = np.full(
            (n_forecasts, max_weeks, ny, nx),
            np.nan,
            dtype=np.float32,
        )
        init_values = np.full(
            (n_forecasts, ny, nx),
            np.nan,
            dtype=np.float32,
        )
        valid_time_values = np.full(
            (n_forecasts, max_weeks),
            np.datetime64("NaT"),
            dtype="datetime64[ns]",
        )

        for i, (valid_dates, init_date) in enumerate(
            zip(valid_dates_by_forecast, init_dates)
        ):
            n_valid = len(valid_dates)

            valid_time_values[i, :n_valid] = valid_dates.values.astype(
                "datetime64[ns]"
            )

            init_values[i] = raw_da.sel(
                {TIME_DIM: init_date}
            ).transpose(*SPATIAL_DIMS).values.astype(np.float32, copy=False)

            observed_values[i, :n_valid] = raw_da.sel(
                {TIME_DIM: valid_dates.values}
            ).transpose(TIME_DIM, *SPATIAL_DIMS).values.astype(
                np.float32, copy=False
            )

            for member_idx, ds_member in enumerate(raw_member_datasets):
                member_values[member_idx, i, :n_valid] = (
                    ds_member[DIRECTIONAL_VARIABLE]
                    .isel({FORECAST_DIM: i})
                    .reindex({TIME_DIM: valid_dates.values})
                    .transpose(TIME_DIM, *SPATIAL_DIMS)
                    .values.astype(np.float32, copy=False)
                )

        rollout_week = np.arange(1, max_weeks + 1, dtype=np.int64)

        coords_common = {
            FORECAST_DIM: forecast_starts,
            "rollout_week": rollout_week,
            SPATIAL_DIMS[0]: first_member[SPATIAL_DIMS[0]].values,
            SPATIAL_DIMS[1]: first_member[SPATIAL_DIMS[1]].values,
        }

        member_preds_raw = xr.DataArray(
            member_values,
            dims=("ensemble_member", FORECAST_DIM, "rollout_week", *SPATIAL_DIMS),
            coords={
                "ensemble_member": np.array(seed_values, dtype=np.int64),
                **coords_common,
            },
            name="forecast_raw",
        )

        observed_target = xr.DataArray(
            observed_values,
            dims=(FORECAST_DIM, "rollout_week", *SPATIAL_DIMS),
            coords=coords_common,
            name="observed_target",
        )

        observed_init = xr.DataArray(
            init_values,
            dims=(FORECAST_DIM, *SPATIAL_DIMS),
            coords={
                FORECAST_DIM: forecast_starts,
                SPATIAL_DIMS[0]: coords_common[SPATIAL_DIMS[0]],
                SPATIAL_DIMS[1]: coords_common[SPATIAL_DIMS[1]],
            },
            name="observed_init",
        )

        valid_time = xr.DataArray(
            valid_time_values,
            dims=(FORECAST_DIM, "rollout_week"),
            coords={
                FORECAST_DIM: forecast_starts,
                "rollout_week": rollout_week,
            },
            name="valid_time",
        )

        init_time = xr.DataArray(
            np.array(init_dates, dtype="datetime64[ns]"),
            dims=(FORECAST_DIM,),
            coords={FORECAST_DIM: forecast_starts},
            name="init_time",
        )

        return (
            member_preds_raw,
            observed_target,
            observed_init,
            valid_time,
            init_time,
        )

    finally:
        ds_raw.close()


def calculate_grc_directional_hits(
    *,
    member_preds: xr.DataArray,
    observed_target: xr.DataArray,
    observed_init: xr.DataArray,
) -> dict[str, xr.DataArray]:
    observed_delta = observed_target - observed_init
    member_delta = member_preds - observed_init

    observed_direction = classify_direction(observed_delta)
    member_direction = classify_direction(member_delta)

    member_valid = np.isfinite(member_delta) & np.isfinite(observed_delta)
    member_hit = xr.where(
        member_valid,
        (member_direction == observed_direction).astype(np.float32),
        np.nan,
    )

    ensemble_mean_pred = member_preds.mean(dim="ensemble_member", skipna=True)
    ensemble_median_pred = member_preds.median(dim="ensemble_member", skipna=True)

    mean_delta = ensemble_mean_pred - observed_init
    median_delta = ensemble_median_pred - observed_init

    mean_valid = np.isfinite(mean_delta) & np.isfinite(observed_delta)
    median_valid = np.isfinite(median_delta) & np.isfinite(observed_delta)

    mean_hit = xr.where(
        mean_valid,
        (classify_direction(mean_delta) == observed_direction).astype(np.float32),
        np.nan,
    )
    median_hit = xr.where(
        median_valid,
        (classify_direction(median_delta) == observed_direction).astype(np.float32),
        np.nan,
    )

    return {
        "member_hit": member_hit,
        "member_valid": member_valid.astype(np.int8),
        "ensemble_mean_hit": mean_hit,
        "ensemble_mean_valid": mean_valid.astype(np.int8),
        "ensemble_median_hit": median_hit,
        "ensemble_median_valid": median_valid.astype(np.int8),
    }


def load_aligned_dp_directional_hits(
    *,
    region: str,
    init_time: xr.DataArray,
    forecast_start_values: np.ndarray,
    rollout_week: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Read saved 8-km DP directional hit/valid fields generated from the exact
    GRC initialization dates and align them to the ensemble forecast cases.
    """
    dp_dir = (
        DP_ROOT
        / region
        / DIRECTIONAL_VARIABLE
        / "generic_all_seasons_average"
    )

    prefix = f"{region}_{DIRECTIONAL_VARIABLE}_generic_all_seasons"

    hit_path = dp_dir / f"{prefix}_directional_hit_by_end_date.nc"
    valid_path = dp_dir / f"{prefix}_directional_valid_by_end_date.nc"

    if not hit_path.exists() or not valid_path.exists():
        raise FileNotFoundError(
            "Missing saved damped-persistence directional fields. Expected:\n"
            f"  {hit_path}\n"
            f"  {valid_path}\n"
            "Run the updated damped-persistence pipeline first."
        )

    ds_hit = xr.open_dataset(hit_path)
    ds_valid = xr.open_dataset(valid_path)

    try:
        hit = ds_hit[next(iter(ds_hit.data_vars))]
        valid = ds_valid[next(iter(ds_valid.data_vars))]

        dp_init_dates = pd.to_datetime(hit["init_date"].values).normalize()
        wanted_init_dates = pd.to_datetime(init_time.values).normalize()

        index_by_date = {
            pd.Timestamp(date): idx
            for idx, date in enumerate(dp_init_dates)
        }

        selected_indices = []
        missing_dates = []

        for date in wanted_init_dates:
            key = pd.Timestamp(date)
            if key not in index_by_date:
                missing_dates.append(str(key.date()))
            else:
                selected_indices.append(index_by_date[key])

        if missing_dates:
            raise KeyError(
                f"{region}: saved DP results do not contain GRC initialization "
                f"dates: {missing_dates[:10]}"
            )

        hit = hit.isel(end_date=selected_indices)
        valid = valid.isel(end_date=selected_indices)

        hit = hit.rename({"end_date": FORECAST_DIM, "lag": "rollout_week"})
        valid = valid.rename({"end_date": FORECAST_DIM, "lag": "rollout_week"})

        hit = hit.assign_coords(
            {
                FORECAST_DIM: forecast_start_values,
                "rollout_week": rollout_week.values,
            }
        )
        valid = valid.assign_coords(
            {
                FORECAST_DIM: forecast_start_values,
                "rollout_week": rollout_week.values,
            }
        )

        hit = hit.transpose(FORECAST_DIM, "rollout_week", *SPATIAL_DIMS)
        valid = valid.transpose(FORECAST_DIM, "rollout_week", *SPATIAL_DIMS)

        return hit.load().astype(np.float32), valid.load().astype(np.int8)

    finally:
        ds_hit.close()
        ds_valid.close()


def add_directional_fields_to_datasets(
    *,
    member_skill_ds: xr.Dataset,
    summary_fields_ds: xr.Dataset,
    forecast_summary_ds: xr.Dataset,
    directional: dict[str, xr.DataArray],
    dp_hit: xr.DataArray,
    dp_valid: xr.DataArray,
) -> None:
    member_hit = directional["member_hit"]
    member_valid = directional["member_valid"]

    # Spatial maps: pool over forecast starts at each grid cell/lead.
    member_hit_rate_grid = (
        member_hit.sum(dim=FORECAST_DIM, skipna=True)
        / member_valid.sum(dim=FORECAST_DIM)
    )

    individual_mean_grid = member_hit_rate_grid.mean(
        dim="ensemble_member", skipna=True
    )
    individual_std_grid = member_hit_rate_grid.std(
        dim="ensemble_member", skipna=True, ddof=0
    )
    individual_range_grid = (
        member_hit_rate_grid.max(dim="ensemble_member", skipna=True)
        - member_hit_rate_grid.min(dim="ensemble_member", skipna=True)
    )

    ensemble_mean_grid = (
        directional["ensemble_mean_hit"].sum(dim=FORECAST_DIM, skipna=True)
        / directional["ensemble_mean_valid"].sum(dim=FORECAST_DIM)
    )
    ensemble_median_grid = (
        directional["ensemble_median_hit"].sum(dim=FORECAST_DIM, skipna=True)
        / directional["ensemble_median_valid"].sum(dim=FORECAST_DIM)
    )
    dp_grid = (
        dp_hit.sum(dim=FORECAST_DIM, skipna=True)
        / dp_valid.sum(dim=FORECAST_DIM)
    )

    member_skill_ds["member_directional_hit_rate"] = (
        member_hit_rate_grid.astype(np.float32)
    )

    summary_fields_ds["individual_mean_directional_hit_rate"] = (
        individual_mean_grid.astype(np.float32)
    )
    summary_fields_ds["individual_std_directional_hit_rate"] = (
        individual_std_grid.astype(np.float32)
    )
    summary_fields_ds["individual_range_directional_hit_rate"] = (
        individual_range_grid.astype(np.float32)
    )
    summary_fields_ds["ensemble_mean_directional_hit_rate"] = (
        ensemble_mean_grid.astype(np.float32)
    )
    summary_fields_ds["ensemble_median_directional_hit_rate"] = (
        ensemble_median_grid.astype(np.float32)
    )
    summary_fields_ds["damped_persistence_directional_hit_rate"] = (
        dp_grid.astype(np.float32)
    )

    summary_fields_ds["individual_mean_directional_skill_vs_DP"] = (
        individual_mean_grid - dp_grid
    ).astype(np.float32)
    summary_fields_ds["ensemble_mean_directional_skill_vs_DP"] = (
        ensemble_mean_grid - dp_grid
    ).astype(np.float32)
    summary_fields_ds["ensemble_median_directional_skill_vs_DP"] = (
        ensemble_median_grid - dp_grid
    ).astype(np.float32)

    # Forecast-start x lead summaries: pool over spatial cells.
    spatial_dims = list(SPATIAL_DIMS)

    member_case_rate = (
        member_hit.sum(dim=spatial_dims, skipna=True)
        / member_valid.sum(dim=spatial_dims)
    )
    mean_case_rate = (
        directional["ensemble_mean_hit"].sum(dim=spatial_dims, skipna=True)
        / directional["ensemble_mean_valid"].sum(dim=spatial_dims)
    )
    median_case_rate = (
        directional["ensemble_median_hit"].sum(dim=spatial_dims, skipna=True)
        / directional["ensemble_median_valid"].sum(dim=spatial_dims)
    )
    dp_case_rate = (
        dp_hit.sum(dim=spatial_dims, skipna=True)
        / dp_valid.sum(dim=spatial_dims)
    )

    forecast_summary_ds["member_directional_hit_rate"] = (
        member_case_rate.astype(np.float32)
    )
    forecast_summary_ds["individual_mean_directional_hit_rate"] = (
        member_case_rate.mean(dim="ensemble_member", skipna=True).astype(np.float32)
    )
    forecast_summary_ds["individual_std_directional_hit_rate"] = (
        member_case_rate.std(
            dim="ensemble_member", skipna=True, ddof=0
        ).astype(np.float32)
    )
    forecast_summary_ds["individual_range_directional_hit_rate"] = (
        member_case_rate.max(dim="ensemble_member", skipna=True)
        - member_case_rate.min(dim="ensemble_member", skipna=True)
    ).astype(np.float32)
    forecast_summary_ds["ensemble_mean_directional_hit_rate"] = (
        mean_case_rate.astype(np.float32)
    )
    forecast_summary_ds["ensemble_median_directional_hit_rate"] = (
        median_case_rate.astype(np.float32)
    )
    forecast_summary_ds["damped_persistence_directional_hit_rate"] = (
        dp_case_rate.astype(np.float32)
    )

    forecast_summary_ds["individual_mean_directional_skill_vs_DP"] = (
        forecast_summary_ds["individual_mean_directional_hit_rate"] - dp_case_rate
    ).astype(np.float32)
    forecast_summary_ds["ensemble_mean_directional_skill_vs_DP"] = (
        mean_case_rate - dp_case_rate
    ).astype(np.float32)
    forecast_summary_ds["ensemble_median_directional_skill_vs_DP"] = (
        median_case_rate - dp_case_rate
    ).astype(np.float32)

    # Keep counts so weekly CSV can pool counts correctly.
    forecast_summary_ds["member_directional_hit_count"] = member_hit.sum(
        dim=spatial_dims, skipna=True
    ).astype(np.int64)
    forecast_summary_ds["member_directional_valid_count"] = member_valid.sum(
        dim=spatial_dims
    ).astype(np.int64)

    forecast_summary_ds["ensemble_mean_directional_hit_count"] = (
        directional["ensemble_mean_hit"].sum(
            dim=spatial_dims, skipna=True
        ).astype(np.int64)
    )
    forecast_summary_ds["ensemble_mean_directional_valid_count"] = (
        directional["ensemble_mean_valid"].sum(
            dim=spatial_dims
        ).astype(np.int64)
    )

    forecast_summary_ds["ensemble_median_directional_hit_count"] = (
        directional["ensemble_median_hit"].sum(
            dim=spatial_dims, skipna=True
        ).astype(np.int64)
    )
    forecast_summary_ds["ensemble_median_directional_valid_count"] = (
        directional["ensemble_median_valid"].sum(
            dim=spatial_dims
        ).astype(np.int64)
    )

    forecast_summary_ds["damped_persistence_directional_hit_count"] = (
        dp_hit.sum(dim=spatial_dims, skipna=True).astype(np.int64)
    )
    forecast_summary_ds["damped_persistence_directional_valid_count"] = (
        dp_valid.sum(dim=spatial_dims).astype(np.int64)
    )


# =============================================================================
# Weekly CSV
# =============================================================================

def build_weekly_csv_summary(
    *,
    region: str,
    var: str,
    forecast_summary_ds: xr.Dataset,
    seed_values: list[int],
) -> pd.DataFrame:
    rows = []

    for rollout_week in forecast_summary_ds["rollout_week"].values:
        ds_week = forecast_summary_ds.sel(rollout_week=rollout_week)

        member_weekly_rmse = ds_week["member_RMSE"].mean(
            dim=FORECAST_DIM,
            skipna=True,
        )

        row = {
            "region": region,
            "variable": var,
            "rollout_week": int(rollout_week),
            "individual_mean_rmse": float(
                member_weekly_rmse.mean(dim="ensemble_member", skipna=True).item()
            ),
            "individual_std_rmse": float(
                member_weekly_rmse.std(
                    dim="ensemble_member", skipna=True, ddof=0
                ).item()
            ),
            "individual_range_rmse": float(
                (
                    member_weekly_rmse.max(dim="ensemble_member", skipna=True)
                    - member_weekly_rmse.min(dim="ensemble_member", skipna=True)
                ).item()
            ),
            "ensemble_mean_rmse": float(
                ds_week["ensemble_mean_RMSE"].mean(
                    dim=FORECAST_DIM, skipna=True
                ).item()
            ),
            "ensemble_median_rmse": float(
                ds_week["ensemble_median_RMSE"].mean(
                    dim=FORECAST_DIM, skipna=True
                ).item()
            ),
        }

        for seed in seed_values:
            row[f"seed_{seed:03d}_rmse"] = float(
                member_weekly_rmse.sel(ensemble_member=seed).item()
            )

        if var == DIRECTIONAL_VARIABLE and "member_directional_hit_count" in ds_week:
            member_hits = ds_week["member_directional_hit_count"].sum(
                dim=FORECAST_DIM
            )
            member_valid = ds_week["member_directional_valid_count"].sum(
                dim=FORECAST_DIM
            )
            member_rates = member_hits / member_valid

            row["individual_mean_directional_hit_rate"] = float(
                member_rates.mean(dim="ensemble_member", skipna=True).item()
            )
            row["individual_std_directional_hit_rate"] = float(
                member_rates.std(
                    dim="ensemble_member", skipna=True, ddof=0
                ).item()
            )
            row["individual_range_directional_hit_rate"] = float(
                (
                    member_rates.max(dim="ensemble_member", skipna=True)
                    - member_rates.min(dim="ensemble_member", skipna=True)
                ).item()
            )

            mean_rate = (
                ds_week["ensemble_mean_directional_hit_count"].sum(dim=FORECAST_DIM)
                / ds_week["ensemble_mean_directional_valid_count"].sum(dim=FORECAST_DIM)
            )
            median_rate = (
                ds_week["ensemble_median_directional_hit_count"].sum(dim=FORECAST_DIM)
                / ds_week["ensemble_median_directional_valid_count"].sum(dim=FORECAST_DIM)
            )
            dp_rate = (
                ds_week["damped_persistence_directional_hit_count"].sum(dim=FORECAST_DIM)
                / ds_week["damped_persistence_directional_valid_count"].sum(dim=FORECAST_DIM)
            )

            row["ensemble_mean_directional_hit_rate"] = float(mean_rate.item())
            row["ensemble_median_directional_hit_rate"] = float(median_rate.item())
            row["damped_persistence_directional_hit_rate"] = float(dp_rate.item())

            row["individual_mean_directional_skill_vs_dp"] = (
                row["individual_mean_directional_hit_rate"]
                - row["damped_persistence_directional_hit_rate"]
            )
            row["ensemble_mean_directional_skill_vs_dp"] = (
                row["ensemble_mean_directional_hit_rate"]
                - row["damped_persistence_directional_hit_rate"]
            )
            row["ensemble_median_directional_skill_vs_dp"] = (
                row["ensemble_median_directional_hit_rate"]
                - row["damped_persistence_directional_hit_rate"]
            )

            for seed in seed_values:
                row[f"seed_{seed:03d}_directional_hit_rate"] = float(
                    member_rates.sel(ensemble_member=seed).item()
                )

        rows.append(row)

    return pd.DataFrame(rows)



def save_ensemble_mean_forecasts(
    *,
    region_dir: Path,
    member_norm: list[xr.Dataset],
    member_raw: list[xr.Dataset],
) -> tuple[Path, Path]:
    """
    Save permanent pointwise ensemble-mean forecast products under:

        <region>/ensemble_mean/forecasts_norm.nc
        <region>/ensemble_mean/forecasts_no-norm.nc
    """
    ensemble_dir = region_dir / "ensemble_mean"
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    norm_aligned = xr.align(*member_norm, join="exact")
    raw_aligned = xr.align(*member_raw, join="exact")

    norm_stack = xr.concat(
        norm_aligned,
        dim=xr.IndexVariable(
            "ensemble_member",
            np.arange(len(norm_aligned), dtype=np.int64),
        ),
    )
    raw_stack = xr.concat(
        raw_aligned,
        dim=xr.IndexVariable(
            "ensemble_member",
            np.arange(len(raw_aligned), dtype=np.int64),
        ),
    )

    ds_ensemble_norm = norm_stack.mean(
        dim="ensemble_member",
        skipna=True,
    )
    ds_ensemble_raw = raw_stack.mean(
        dim="ensemble_member",
        skipna=True,
    )

    ds_ensemble_norm.attrs.update(
        {
            "forecast_product": "ensemble_mean",
            "ensemble_size": len(norm_aligned),
            "aggregation": "pointwise arithmetic mean across ensemble members",
        }
    )
    ds_ensemble_raw.attrs.update(
        {
            "forecast_product": "ensemble_mean",
            "ensemble_size": len(raw_aligned),
            "aggregation": "pointwise arithmetic mean across ensemble members",
        }
    )

    norm_path = ensemble_dir / "forecasts_norm.nc"
    raw_path = ensemble_dir / "forecasts_no-norm.nc"

    ds_ensemble_norm.to_netcdf(
        norm_path,
        encoding=compressed_encoding(ds_ensemble_norm),
    )
    ds_ensemble_raw.to_netcdf(
        raw_path,
        encoding=compressed_encoding(ds_ensemble_raw),
    )

    print(f"[ensemble mean] saved: {norm_path}")
    print(f"[ensemble mean] saved: {raw_path}")

    return norm_path, raw_path


def add_ensemble_mean_forecast_means(
    *,
    forecast_summary_ds: xr.Dataset,
    member_preds: xr.DataArray,
    gt: xr.DataArray,
    var: str,
) -> None:
    """
    Add spatially averaged GT and ensemble-mean forecast series to the compact
    forecast_start_date x rollout_week summary file.
    """
    ensemble_mean_pred = member_preds.mean(
        dim="ensemble_member",
        skipna=True,
    )

    forecast_summary_ds[f"{var}_ground_truth_mean"] = gt.mean(
        dim=list(SPATIAL_DIMS),
        skipna=True,
    ).astype(np.float32)

    forecast_summary_ds[f"{var}_ensemble_mean_forecast_mean"] = (
        ensemble_mean_pred.mean(
            dim=list(SPATIAL_DIMS),
            skipna=True,
        ).astype(np.float32)
    )

# =============================================================================
# Saving
# =============================================================================

def compressed_encoding(ds: xr.Dataset) -> dict:
    encoding = {}
    for name, da in ds.data_vars.items():
        if np.issubdtype(da.dtype, np.floating):
            encoding[name] = {
                "zlib": True,
                "complevel": 4,
                "dtype": "float32",
            }
        elif np.issubdtype(da.dtype, np.integer):
            encoding[name] = {
                "zlib": True,
                "complevel": 4,
            }
    return encoding


def save_variable_outputs(
    *,
    region: str,
    var: str,
    region_dir: Path,
    member_skill_ds: xr.Dataset,
    summary_fields_ds: xr.Dataset,
    forecast_summary_ds: xr.Dataset,
    weekly_csv: pd.DataFrame,
    seed_values: list[int],
) -> None:
    var_dir = region_dir / "errors" / var
    var_dir.mkdir(parents=True, exist_ok=True)

    member_path = var_dir / "member_skill_fields.nc"
    summary_fields_path = var_dir / "skill_summary_fields.nc"
    forecast_summary_path = var_dir / "forecast_summary_by_start_and_lag.nc"
    weekly_csv_path = var_dir / "skill_by_rollout_week.csv"

    common_attrs = {
        "region": region,
        "variable": var,
        "ensemble_members": ",".join(str(s) for s in seed_values),
        "n_ensemble_members": len(seed_values),
        "rollout_week_definition": "Lead weeks 1..13; lag 0 excluded.",
    }

    if var == DIRECTIONAL_VARIABLE:
        common_attrs.update(
            {
                "direction_definition": (
                    "drying if change from observed initialization is < 0; "
                    "wetting if change is >= 0"
                ),
                "directional_hit_definition": (
                    "Forecast and observed binary direction classes match."
                ),
                "directional_baseline": str(DP_ROOT),
            }
        )

    member_skill_ds.attrs.update(common_attrs)
    summary_fields_ds.attrs.update(common_attrs)
    forecast_summary_ds.attrs.update(common_attrs)

    member_skill_ds.to_netcdf(
        member_path,
        encoding=compressed_encoding(member_skill_ds),
    )
    summary_fields_ds.to_netcdf(
        summary_fields_path,
        encoding=compressed_encoding(summary_fields_ds),
    )
    forecast_summary_ds.to_netcdf(
        forecast_summary_path,
        encoding=compressed_encoding(forecast_summary_ds),
    )
    weekly_csv.to_csv(weekly_csv_path, index=False)

    print(f"    Saved: {member_path}")
    print(f"    Saved: {summary_fields_path}")
    print(f"    Saved: {forecast_summary_path}")
    print(f"    Saved: {weekly_csv_path}")


# =============================================================================
# Region runner
# =============================================================================

def run_region(region: str) -> pd.DataFrame:
    region_dir = FORECAST_ROOT / region
    raw_norm_path = region_dir / RAW_NORM_FILE

    if not raw_norm_path.exists():
        raise FileNotFoundError(f"Missing normalized ground truth: {raw_norm_path}")

    seed_dirs = discover_seed_dirs(region_dir)
    seed_values = [seed_value_from_dir(p) for p in seed_dirs]

    ds_gt_norm = xr.open_dataset(raw_norm_path)
    member_norm = [
        xr.open_dataset(seed_dir / FORECAST_FILE_NORM)
        for seed_dir in seed_dirs
    ]
    member_raw = [
        xr.open_dataset(seed_dir / FORECAST_FILE_RAW)
        for seed_dir in seed_dirs
    ]

    try:
        save_ensemble_mean_forecasts(
            region_dir=region_dir,
            member_norm=member_norm,
            member_raw=member_raw,
        )

        verify_forecast_coordinates(
            ds_gt=ds_gt_norm,
            member_datasets=member_norm,
            seed_dirs=seed_dirs,
        )

        variables = validate_and_get_variables(
            ds_gt=ds_gt_norm,
            member_datasets=member_norm,
            requested_variables=VARIABLES,
        )

        print("\n" + "=" * 88)
        print(f"Region: {region}")
        print(f"Seeds: {seed_values}")
        print(f"Variables: {variables}")
        print(f"Errors directory: {region_dir / 'errors'}")
        print("=" * 88)

        directional_cache = None
        if DIRECTIONAL_VARIABLE in variables:
            print(f"\n  Preparing {DIRECTIONAL_VARIABLE} directional arrays...")

            (
                raw_member_preds,
                raw_observed_target,
                raw_observed_init,
                directional_valid_time,
                directional_init_time,
            ) = build_directional_arrays(
                region=region,
                raw_member_datasets=member_raw,
                seed_values=seed_values,
            )

            warn_about_partial_member_missingness(
                raw_member_preds,
                region=region,
                var=f"{DIRECTIONAL_VARIABLE} directional",
            )

            directional_hits = calculate_grc_directional_hits(
                member_preds=raw_member_preds,
                observed_target=raw_observed_target,
                observed_init=raw_observed_init,
            )

            dp_hit, dp_valid = load_aligned_dp_directional_hits(
                region=region,
                init_time=directional_init_time,
                forecast_start_values=raw_member_preds[FORECAST_DIM].values,
                rollout_week=raw_member_preds["rollout_week"],
            )

            directional_cache = {
                "valid_time": directional_valid_time,
                "hits": directional_hits,
                "dp_hit": dp_hit,
                "dp_valid": dp_valid,
            }

        region_csv_outputs = []

        for var in variables:
            print(f"\n  Processing {region} | {var}")

            member_preds, gt_compact, valid_time = build_compact_member_and_gt_arrays(
                var=var,
                ds_gt=ds_gt_norm,
                member_datasets=member_norm,
                seed_values=seed_values,
            )

            warn_about_partial_member_missingness(
                member_preds,
                region=region,
                var=var,
            )

            member_skill_ds, summary_fields_ds = calculate_spatial_rmse_fields(
                member_preds=member_preds,
                gt=gt_compact,
            )

            forecast_summary_ds = calculate_forecast_start_rmse_summary(
                member_preds=member_preds,
                gt=gt_compact,
                valid_time=valid_time,
            )

            add_ensemble_mean_forecast_means(
                forecast_summary_ds=forecast_summary_ds,
                member_preds=member_preds,
                gt=gt_compact,
                var=var,
            )

            if var == DIRECTIONAL_VARIABLE:
                if directional_cache is None:
                    raise RuntimeError("Directional cache was not built.")

                add_directional_fields_to_datasets(
                    member_skill_ds=member_skill_ds,
                    summary_fields_ds=summary_fields_ds,
                    forecast_summary_ds=forecast_summary_ds,
                    directional=directional_cache["hits"],
                    dp_hit=directional_cache["dp_hit"],
                    dp_valid=directional_cache["dp_valid"],
                )

            weekly_csv = build_weekly_csv_summary(
                region=region,
                var=var,
                forecast_summary_ds=forecast_summary_ds,
                seed_values=seed_values,
            )

            save_variable_outputs(
                region=region,
                var=var,
                region_dir=region_dir,
                member_skill_ds=member_skill_ds,
                summary_fields_ds=summary_fields_ds,
                forecast_summary_ds=forecast_summary_ds,
                weekly_csv=weekly_csv,
                seed_values=seed_values,
            )

            region_csv_outputs.append(weekly_csv)

        region_summary = pd.concat(region_csv_outputs, ignore_index=True)

        region_errors_dir = region_dir / "errors"
        region_errors_dir.mkdir(parents=True, exist_ok=True)

        region_summary_path = (
            region_errors_dir / "all_variables_skill_by_rollout_week.csv"
        )
        region_summary.to_csv(region_summary_path, index=False)

        print(f"\nSaved regional combined summary: {region_summary_path}")

        return region_summary

    finally:
        ds_gt_norm.close()
        for ds in member_norm:
            ds.close()
        for ds in member_raw:
            ds.close()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    all_region_summaries = []

    for region in REGIONS:
        all_region_summaries.append(run_region(region))

    combined_df = pd.concat(all_region_summaries, ignore_index=True)

    combined_errors_dir = FORECAST_ROOT / "errors"
    combined_errors_dir.mkdir(parents=True, exist_ok=True)

    combined_path = (
        combined_errors_dir
        / "all_regions_all_variables_skill_by_rollout_week.csv"
    )
    combined_df.to_csv(combined_path, index=False)

    print("\n" + "=" * 88)
    print(f"Saved all-region summary: {combined_path}")
    print("=" * 88)

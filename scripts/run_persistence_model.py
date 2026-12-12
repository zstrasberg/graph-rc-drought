from __future__ import annotations

from pathlib import Path
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.persistence_model.persistence_model import (
    AnchorDate,
    PersistenceModel,
)
from src.paths import DATA_ROOT, FINAL_GRC_FORECAST_ROOT, RESULTS_ROOT


DEFAULT_OUT_DIR = str(RESULTS_ROOT / "persistence_baselines" / "damped")


DEFAULT_GRC_FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT


def load_grc_aligned_end_dates(
    *,
    forecast_root: Path,
    region: str,
    ds_raw: xr.Dataset,
    varname: str,
    max_lag: int,
) -> tuple[list[str], pd.DataFrame]:
    """
    Derive exact persistence-baseline forecast cases from the completed GRC forecasts.

    GRC forecast files contain autonomous forecast weeks only, so the first
    valid GRC forecast time is lead week 1. The true initialization is the
    raw weekly timestep immediately before that first valid time.

    For each GRC case:
        Baseline initialization = raw timestep immediately before GRC week 1
        Baseline end date       = initialization + max_lag weeks

    Passing those exact end dates into evaluate_end_dates() causes the persistence
    model to initialize on the exact same weekly date as the GRC forecast.
    """
    forecast_path = (
        forecast_root / region / "seed_000" / "forecasts_no-norm.nc"
    )

    if not forecast_path.exists():
        raise FileNotFoundError(
            f"Missing GRC forecast file for aligned persistence cases: {forecast_path}"
        )

    ds_fcst = xr.open_dataset(forecast_path)

    try:
        if varname not in ds_fcst:
            raise KeyError(f"{varname!r} not found in {forecast_path}")

        da = ds_fcst[varname]
        forecast_dim = "forecast_start_date"
        time_dim = "time"

        spatial_dims = tuple(
            dim for dim in da.dims
            if dim not in {forecast_dim, time_dim}
        )

        raw_times = pd.DatetimeIndex(ds_raw[time_dim].values)

        end_dates: list[str] = []
        rows: list[dict] = []

        labeled_starts = pd.DatetimeIndex(
            ds_fcst[forecast_dim].values
        )

        for forecast_idx, labeled_start in enumerate(labeled_starts):
            case = da.isel({forecast_dim: forecast_idx})

            available = np.isfinite(case).any(dim=spatial_dims).values
            valid_indices = np.flatnonzero(available)

            if len(valid_indices) < max_lag:
                raise ValueError(
                    f"{region} | {labeled_start:%Y-%m-%d}: found only "
                    f"{len(valid_indices)} valid GRC weeks; expected at least "
                    f"{max_lag}."
                )

            first_valid_time = pd.Timestamp(
                case[time_dim].values[valid_indices[0]]
            )

            raw_index = raw_times.get_indexer(
                [first_valid_time],
                method=None,
            )[0]

            if raw_index < 0:
                raise KeyError(
                    f"{region} | {labeled_start:%Y-%m-%d}: first GRC valid "
                    f"time {first_valid_time:%Y-%m-%d} not found exactly in "
                    "the raw 8-km source data."
                )

            if raw_index == 0:
                raise ValueError(
                    f"{region} | {labeled_start:%Y-%m-%d}: cannot derive "
                    "initialization because first valid time is the first "
                    "raw-data timestep."
                )

            init_time = raw_times[raw_index - 1]
            end_time = init_time + pd.Timedelta(weeks=max_lag)

            end_dates.append(str(end_time.date()))

            rows.append(
                {
                    "forecast_start_date": labeled_start,
                    "first_valid_time": first_valid_time,
                    "init_date": init_time,
                    "end_date": end_time,
                    "forecast_start_month": labeled_start.month,
                }
            )

        mapping = pd.DataFrame(rows)

        if mapping["end_date"].duplicated().any():
            dupes = mapping.loc[
                mapping["end_date"].duplicated(keep=False),
                ["forecast_start_date", "init_date", "end_date"],
            ]
            raise ValueError(
                "Duplicate GRC-aligned persistence end dates were generated:\n"
                f"{dupes}"
            )

        return end_dates, mapping

    finally:
        ds_fcst.close()


def save_grc_aligned_directional_summary_by_season(
    *,
    results: dict,
    mapping: pd.DataFrame,
    out_csv: Path,
) -> None:
    """
    Save pooled directional hit rates for Overall / Jan / Apr / Jul / Oct
    using the exact GRC-aligned persistence forecast cases.
    """
    season_labels = {
        1: "Jan Forecast Starts",
        4: "Apr Forecast Starts",
        7: "Jul Forecast Starts",
        10: "Oct Forecast Starts",
    }

    hit = results["directional_hit_by_end_date"]
    valid = results["directional_valid_by_end_date"]

    spatial_dims = [
        d for d in hit.dims
        if d not in {"end_date", "lag"}
    ]

    mapping = mapping.copy()
    mapping["end_date_key"] = mapping["end_date"].dt.strftime("%Y-%m-%d")
    mapping["forecast_group"] = (
        mapping["forecast_start_month"]
        .map(season_labels)
        .fillna("Other Forecast Starts")
    )

    rows = []

    groups = [("Overall", mapping)]

    for group_name in [
        "Jan Forecast Starts",
        "Apr Forecast Starts",
        "Jul Forecast Starts",
        "Oct Forecast Starts",
    ]:
        groups.append(
            (
                group_name,
                mapping[mapping["forecast_group"] == group_name],
            )
        )

    available_end_dates = set(str(v) for v in hit["end_date"].values)

    for group_name, group_df in groups:
        group_dates = [
            d for d in group_df["end_date_key"].tolist()
            if d in available_end_dates
        ]

        if not group_dates:
            continue

        hit_group = hit.sel(end_date=group_dates)
        valid_group = valid.sel(end_date=group_dates)

        hit_count = hit_group.sum(
            dim=["end_date", *spatial_dims],
            skipna=True,
        )
        valid_count = valid_group.sum(
            dim=["end_date", *spatial_dims]
        )
        hit_rate = hit_count / valid_count

        for lag in hit_rate["lag"].values:
            rows.append(
                {
                    "forecast_group": group_name,
                    "lag": int(lag),
                    "directional_hit_count": int(
                        hit_count.sel(lag=lag).item()
                    ),
                    "directional_valid_count": int(
                        valid_count.sel(lag=lag).item()
                    ),
                    "directional_hit_rate": float(
                        hit_rate.sel(lag=lag).item()
                    ),
                }
            )

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def load_end_dates(
    path: str = "src/configs/hparam_opt_periods_3mo.csv",
    region: str = "san_joaquin",
) -> list[str]:
    df = pd.read_csv(path)
    df = df[df["region"] == region].copy()

    if "end" not in df.columns:
        raise ValueError(f"Expected column 'end' in {path}")

    return pd.to_datetime(df["end"]).dt.strftime("%Y-%m-%d").tolist()


def get_default_anchors() -> list[AnchorDate]:
    return [
        AnchorDate("jan01", 1, 1),
        AnchorDate("apr01", 4, 1),
        AnchorDate("jul01", 7, 1),
        AnchorDate("oct01", 10, 1),
    ]


def save_failures(results: dict, failures_path: Path) -> None:
    if results["failures"]:
        failures_df = pd.DataFrame(
            [{"end_date": k, "error": v} for k, v in results["failures"].items()]
        )
        failures_df.to_csv(failures_path, index=False)


def save_summary_csv(results: dict, out_csv: Path) -> None:
    df = pd.DataFrame(
        {
            "lag": results["mean_nrmse_by_lag"]["lag"].values,
            "mean_nrmse": results["mean_nrmse_by_lag"].values,
            "std_nrmse": results["std_nrmse_by_lag"].values,
            "se_nrmse": results["se_nrmse_by_lag"].values,
            "n_nrmse": results["n_nrmse_by_lag"].values,
            "mean_rmse": results["mean_rmse_by_lag"].values,
            "std_rmse": results["std_rmse_by_lag"].values,
            "se_rmse": results["se_rmse_by_lag"].values,
            "n_rmse": results["n_rmse_by_lag"].values,
            "directional_hit_count": results[
                "directional_hit_count_by_lag"
            ].values,
            "directional_valid_count": results[
                "directional_valid_count_by_lag"
            ].values,
            "directional_hit_rate": results[
                "directional_hit_rate_by_lag"
            ].values,
        }
    )
    df.to_csv(out_csv, index=False)


def plot_mean_nrmse(results: dict, out_png: Path, title: str) -> None:
    mean_nrmse = results["mean_nrmse_by_lag"]
    se_nrmse = results["se_nrmse_by_lag"]

    lags = mean_nrmse["lag"].values
    mean_vals = mean_nrmse.values
    se_vals = se_nrmse.values

    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(lags, mean_vals, marker="o", label="Mean persistence nRMSE")
    plt.fill_between(
        lags,
        mean_vals - se_vals,
        mean_vals + se_vals,
        alpha=0.25,
        label="±1 SE",
    )
    plt.axhline(1.0, linestyle="--", linewidth=1, label="Climatology nRMSE = 1")
    plt.xlabel("Lead week")
    plt.ylabel("nRMSE")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_directional_hit_rate(results: dict, out_png: Path, title: str) -> None:
    hit_rate = results["directional_hit_rate_by_lag"]

    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(
        hit_rate["lag"].values,
        100.0 * hit_rate.values,
        marker="o",
        label="Damped persistence directional hit rate",
    )
    plt.axhline(50.0, linestyle="--", linewidth=1, label="50% reference")
    plt.xlabel("Lead week")
    plt.ylabel("Directional hit rate (%)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def save_directional_outputs(
    results: dict,
    out_dir: Path,
    prefix: str,
) -> None:
    """
    Save directional outputs for one evaluated collection of forecast cases.
    """
    results["directional_hit_by_end_date"].to_netcdf(
        out_dir / f"{prefix}_directional_hit_by_end_date.nc"
    )
    results["directional_valid_by_end_date"].to_netcdf(
        out_dir / f"{prefix}_directional_valid_by_end_date.nc"
    )
    results["directional_hit_rate_by_end_date"].to_netcdf(
        out_dir / f"{prefix}_directional_hit_rate_by_end_date.nc"
    )
    results["directional_hit_rate_grid"].to_netcdf(
        out_dir / f"{prefix}_directional_hit_rate_grid.nc"
    )

    summary_ds = xr.Dataset(
        {
            "directional_hit_count": results["directional_hit_count_by_lag"],
            "directional_valid_count": results["directional_valid_count_by_lag"],
            "directional_hit_rate": results["directional_hit_rate_by_lag"],
        }
    )
    summary_ds.attrs.update(
        {
            "direction_definition": "drying if delta < 0; wetting if delta >= 0",
            "hit_definition": (
                "Forecast and observed change from initialization have the same "
                "binary direction."
            ),
            "lag_definition": "Lead weeks 1..max_lag; lag 0 excluded.",
        }
    )
    summary_ds.to_netcdf(
        out_dir / f"{prefix}_directional_skill_by_lag.nc"
    )


def average_seasonal_average_results(
    seasonal_results: dict[str, dict],
    persistence_type: str = "damped",
) -> dict:
    """
    Season-balanced RMSE/nRMSE means, pooled-case SE, and pooled directional
    hit rate across all valid grid-cell x forecast-case observations.
    """
    season_labels = list(seasonal_results.keys())

    mean_nrmse_by_season = xr.concat(
        [
            seasonal_results[s]["mean_nrmse_by_lag"].expand_dims(season=[s])
            for s in season_labels
        ],
        dim="season",
    )
    mean_rmse_by_season = xr.concat(
        [
            seasonal_results[s]["mean_rmse_by_lag"].expand_dims(season=[s])
            for s in season_labels
        ],
        dim="season",
    )

    overall_mean_nrmse = mean_nrmse_by_season.mean(dim="season", skipna=True)
    overall_mean_rmse = mean_rmse_by_season.mean(dim="season", skipna=True)

    nrmse_cases = []
    rmse_cases = []

    for season in season_labels:
        nrmse = seasonal_results[season]["nrmse_by_end_date"].rename(
            {"end_date": "case"}
        )
        rmse = seasonal_results[season]["rmse_by_end_date"].rename(
            {"end_date": "case"}
        )

        nrmse_ids = [
            f"{season}_{str(v)}"
            for v in seasonal_results[season]["nrmse_by_end_date"]["end_date"].values
        ]
        rmse_ids = [
            f"{season}_{str(v)}"
            for v in seasonal_results[season]["rmse_by_end_date"]["end_date"].values
        ]

        nrmse_cases.append(nrmse.assign_coords(case=nrmse_ids))
        rmse_cases.append(rmse.assign_coords(case=rmse_ids))

    all_nrmse_by_case = xr.concat(nrmse_cases, dim="case")
    all_rmse_by_case = xr.concat(rmse_cases, dim="case")

    std_nrmse_by_lag = all_nrmse_by_case.std(dim="case", skipna=True)
    n_nrmse_by_lag = all_nrmse_by_case.count(dim="case")
    se_nrmse_by_lag = std_nrmse_by_lag / np.sqrt(n_nrmse_by_lag)

    std_rmse_by_lag = all_rmse_by_case.std(dim="case", skipna=True)
    n_rmse_by_lag = all_rmse_by_case.count(dim="case")
    se_rmse_by_lag = std_rmse_by_lag / np.sqrt(n_rmse_by_lag)

    # Pool directional hit/valid fields over every seasonal case.
    all_hit = xr.concat(
        [
            seasonal_results[s]["directional_hit_by_end_date"]
            for s in season_labels
        ],
        dim="end_date",
    )
    all_valid = xr.concat(
        [
            seasonal_results[s]["directional_valid_by_end_date"]
            for s in season_labels
        ],
        dim="end_date",
    )

    spatial_dims = [
        d for d in all_hit.dims
        if d not in {"end_date", "lag"}
    ]

    directional_hit_count_by_lag = all_hit.sum(
        dim=["end_date", *spatial_dims],
        skipna=True,
    )
    directional_valid_count_by_lag = all_valid.sum(
        dim=["end_date", *spatial_dims]
    )
    directional_hit_rate_by_lag = (
        directional_hit_count_by_lag / directional_valid_count_by_lag
    )

    directional_hit_rate_grid = (
        all_hit.sum(dim="end_date", skipna=True)
        / all_valid.sum(dim="end_date")
    )

    directional_hit_rate_by_end_date = (
        all_hit.sum(dim=spatial_dims, skipna=True)
        / all_valid.sum(dim=spatial_dims)
    )

    overall_mean_nrmse.name = f"season_balanced_mean_{persistence_type}_persistence_nRMSE"
    std_nrmse_by_lag.name = f"pooled_case_std_{persistence_type}_persistence_nRMSE"
    se_nrmse_by_lag.name = f"pooled_case_se_{persistence_type}_persistence_nRMSE"
    n_nrmse_by_lag.name = f"pooled_case_n_{persistence_type}_persistence_nRMSE"

    overall_mean_rmse.name = f"season_balanced_mean_{persistence_type}_persistence_RMSE"
    std_rmse_by_lag.name = f"pooled_case_std_{persistence_type}_persistence_RMSE"
    se_rmse_by_lag.name = f"pooled_case_se_{persistence_type}_persistence_RMSE"
    n_rmse_by_lag.name = f"pooled_case_n_{persistence_type}_persistence_RMSE"

    directional_hit_count_by_lag.name = "directional_hit_count"
    directional_valid_count_by_lag.name = "directional_valid_count"
    directional_hit_rate_by_lag.name = "directional_hit_rate"
    directional_hit_rate_grid.name = "directional_hit_rate_grid"
    directional_hit_rate_by_end_date.name = "directional_hit_rate_by_end_date"

    return {
        "mean_nrmse_by_lag": overall_mean_nrmse,
        "std_nrmse_by_lag": std_nrmse_by_lag,
        "se_nrmse_by_lag": se_nrmse_by_lag,
        "n_nrmse_by_lag": n_nrmse_by_lag,
        "mean_rmse_by_lag": overall_mean_rmse,
        "std_rmse_by_lag": std_rmse_by_lag,
        "se_rmse_by_lag": se_rmse_by_lag,
        "n_rmse_by_lag": n_rmse_by_lag,
        "mean_nrmse_by_season": mean_nrmse_by_season,
        "mean_rmse_by_season": mean_rmse_by_season,
        "all_nrmse_by_case": all_nrmse_by_case,
        "all_rmse_by_case": all_rmse_by_case,
        "directional_hit_by_end_date": all_hit,
        "directional_valid_by_end_date": all_valid,
        "directional_hit_rate_by_end_date": directional_hit_rate_by_end_date,
        "directional_hit_count_by_lag": directional_hit_count_by_lag,
        "directional_valid_count_by_lag": directional_valid_count_by_lag,
        "directional_hit_rate_by_lag": directional_hit_rate_by_lag,
        "directional_hit_rate_grid": directional_hit_rate_grid,
        "failures": {
            season: seasonal_results[season]["failures"]
            for season in season_labels
        },
    }


def save_seasonal_average_components(
    averaged_results: dict,
    out_dir: Path,
    prefix: str,
) -> None:
    averaged_results["mean_nrmse_by_season"].to_netcdf(
        out_dir / f"{prefix}_mean_nrmse_by_season.nc"
    )
    averaged_results["mean_rmse_by_season"].to_netcdf(
        out_dir / f"{prefix}_mean_rmse_by_season.nc"
    )

    df = averaged_results["mean_nrmse_by_season"].to_pandas()
    df.to_csv(out_dir / f"{prefix}_mean_nrmse_by_season.csv")


def save_all_seasons_rmse_by_end_date_and_year(
    seasonal_results: dict[str, dict],
    out_dir: Path,
    prefix: str,
) -> None:
    rmse_by_season = []

    for season, season_results in seasonal_results.items():
        rmse = season_results["rmse_by_end_date"].copy()
        rmse = rmse.assign_coords(
            forecast_season=("end_date", [season] * rmse.sizes["end_date"])
        )
        rmse_by_season.append(rmse)

    all_rmse_by_end_date = xr.concat(
        rmse_by_season,
        dim="end_date",
        data_vars="all",
        coords="minimal",
        compat="override",
        join="outer",
    )

    combined_path = out_dir / f"{prefix}_rmse_by_end_date.nc"
    all_rmse_by_end_date.to_netcdf(combined_path)

    end_year = pd.to_datetime(
        all_rmse_by_end_date["end_date"].values
    ).year

    all_rmse_by_end_date = all_rmse_by_end_date.assign_coords(
        end_year=("end_date", end_year)
    )

    mean_rmse_by_end_year = (
        all_rmse_by_end_date
        .groupby("end_year")
        .mean(dim="end_date", skipna=True)
    )

    yearly_path = out_dir / f"{prefix}_mean_rmse_by_end_year.nc"
    mean_rmse_by_end_year.to_netcdf(yearly_path)

    print(f"Saved all-season RMSE by end date to: {combined_path}")
    print(f"Saved mean RMSE by end year to: {yearly_path}")


def save_all_seasons_summary_csv(
    seasonal_results: dict,
    averaged_results: dict,
    out_csv: Path,
) -> None:
    rows = []

    for season, res in seasonal_results.items():
        for lag in res["mean_nrmse_by_lag"]["lag"].values:
            rows.append(
                {
                    "season": season,
                    "lag": int(lag),
                    "mean_nrmse": float(
                        res["mean_nrmse_by_lag"].sel(lag=lag).item()
                    ),
                    "std_nrmse": float(
                        res["std_nrmse_by_lag"].sel(lag=lag).item()
                    ),
                    "mean_rmse": float(
                        res["mean_rmse_by_lag"].sel(lag=lag).item()
                    ),
                    "directional_hit_count": int(
                        res["directional_hit_count_by_lag"].sel(lag=lag).item()
                    ),
                    "directional_valid_count": int(
                        res["directional_valid_count_by_lag"].sel(lag=lag).item()
                    ),
                    "directional_hit_rate": float(
                        res["directional_hit_rate_by_lag"].sel(lag=lag).item()
                    ),
                }
            )

    for lag in averaged_results["mean_nrmse_by_lag"]["lag"].values:
        rows.append(
            {
                "season": "all_seasons_mean",
                "lag": int(lag),
                "mean_nrmse": float(
                    averaged_results["mean_nrmse_by_lag"].sel(lag=lag).item()
                ),
                "std_nrmse": float(
                    averaged_results["std_nrmse_by_lag"].sel(lag=lag).item()
                ),
                "mean_rmse": float(
                    averaged_results["mean_rmse_by_lag"].sel(lag=lag).item()
                ),
                "directional_hit_count": int(
                    averaged_results["directional_hit_count_by_lag"]
                    .sel(lag=lag)
                    .item()
                ),
                "directional_valid_count": int(
                    averaged_results["directional_valid_count_by_lag"]
                    .sel(lag=lag)
                    .item()
                ),
                "directional_hit_rate": float(
                    averaged_results["directional_hit_rate_by_lag"]
                    .sel(lag=lag)
                    .item()
                ),
            }
        )

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run raw or damped persistence baseline forecasts and evaluation "
            "from END dates."
        )
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["project", "generic-season", "generic-all-seasons"],
        default="project",
    )
    parser.add_argument("--region", type=str, default="san_joaquin")
    parser.add_argument("--varname", type=str, default="SPEI3")
    parser.add_argument(
        "--persistence-type",
        type=str,
        choices=["damped", "raw"],
        default="damped",
        help=(
            "Persistence forecast type: 'damped' multiplies the initialization "
            "field by the lead-dependent ACF; 'raw' holds the initialization "
            "field constant at every lead."
        ),
    )
    parser.add_argument("--max-lag", type=int, default=13)
    parser.add_argument("--buffer-days", type=int, default=14)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument(
        "--config-path",
        type=str,
        default="src/configs/hparam_opt_periods_3mo.csv",
    )
    parser.add_argument("--spatial-dims", nargs=2, default=["x", "y"])
    parser.add_argument("--normalize-start", type=str, default=None)
    parser.add_argument("--no-clamp-rho", action="store_true")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--forecast-root",
        type=Path,
        default=DEFAULT_GRC_FORECAST_ROOT,
        help="Forecast root used by --mode grc-aligned.",
    )

    parser.add_argument(
        "--season",
        type=str,
        choices=["jan01", "apr01", "jul01", "oct01"],
        default=None,
    )
    parser.add_argument("--start-year", type=int, default=1980)
    parser.add_argument("--end-year", type=int, default=2024)

    args = parser.parse_args()

    region = args.region
    varname = args.varname

    nc_path = Path(
        DATA_ROOT / "regions" / region / "processed"
        / f"{region}_weekly_19791007_20241006_8km.nc"
    )

    if args.mode == "project":
        run_label = "project_end_dates"
    elif args.mode == "generic-season":
        if args.season is None:
            raise ValueError("--season is required when --mode generic-season")
        run_label = f"generic_{args.season}_start"
    elif args.mode == "generic-all-seasons":
        run_label = "generic_all_seasons_average"
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    out_dir = Path(args.out_dir) / region / varname / run_label
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Opening dataset: {nc_path}")
    ds = xr.open_dataset(nc_path)

    try:
        model = PersistenceModel(
            ds=ds,
            varname=varname,
            spatial_dims=tuple(args.spatial_dims),
            max_lag=args.max_lag,
            buffer_days=args.buffer_days,
            min_samples=args.min_samples,
            clamp_rho=not args.no_clamp_rho,
            normalize_start=args.normalize_start,
            persistence_type=args.persistence_type,
        )

        print("Computing seasonal/start-date-conditioned ACFs...")
        model.fit_acfs(get_default_anchors())

        acf_ds = model.acfs_to_dataset()
        acf_out_path = out_dir / f"{region}_{varname}_seasonal_acfs.nc"
        acf_ds.to_netcdf(acf_out_path)
        print(f"Saved ACFs to: {acf_out_path}")

        if args.mode == "project":
            end_dates = load_end_dates(
                path=args.config_path,
                region=region,
            )
            title = f"{region}: {varname} {args.persistence_type} persistence"
            results = model.evaluate_end_dates(
                end_dates=end_dates,
                anchor_label=None,
                skip_failed=True,
                verbose=True,
            )

        elif args.mode == "generic-season":
            end_dates = model.generic_season_end_dates(
                anchor_label=args.season,
                start_year=args.start_year,
                end_year=args.end_year,
            )
            title = (
                f"{region}: {varname} {args.persistence_type} persistence\n"
                f"Generic forecasts starting near {args.season}"
            )
            results = model.evaluate_end_dates(
                end_dates=end_dates,
                anchor_label=args.season,
                skip_failed=True,
                verbose=True,
            )

        else:
            # ------------------------------------------------------------
            # generic-all-seasons
            #
            # This mode now uses the exact GRC hindcast initialization dates
            # rather than synthetic calendar dates. Forecast cases are still
            # grouped by the GRC Jan/Apr/Jul/Oct forecast-start labels.
            # ------------------------------------------------------------
            grc_end_dates, grc_mapping = load_grc_aligned_end_dates(
                forecast_root=args.forecast_root,
                region=region,
                ds_raw=ds,
                varname=varname,
                max_lag=args.max_lag,
            )

            mapping_path = out_dir / (
                f"{region}_{varname}_generic_all_seasons_grc_dates.csv"
            )
            grc_mapping.to_csv(mapping_path, index=False)

            print(
                f"Loaded {len(grc_end_dates)} exact GRC-aligned forecast cases."
            )
            print(f"Saved GRC/persistence alignment table to: {mapping_path}")

            month_to_season = {
                1: "jan01",
                4: "apr01",
                7: "jul01",
                10: "oct01",
            }

            seasonal_results = {}

            for month, season in month_to_season.items():
                season_rows = grc_mapping[
                    grc_mapping["forecast_start_month"] == month
                ].copy()

                if season_rows.empty:
                    print(
                        f"No GRC forecast starts found for {season}; skipping."
                    )
                    continue

                season_end_dates = (
                    season_rows["end_date"]
                    .dt.strftime("%Y-%m-%d")
                    .tolist()
                )

                print("")
                print("============================================================")
                print(
                    f"Evaluating exact GRC-aligned persistence cases for {season}: "
                    f"{len(season_end_dates)} cases"
                )
                print("============================================================")

                # anchor_label=None is intentional. The exact GRC
                # initialization date selects the nearest fitted seasonal ACF.
                season_results = model.evaluate_end_dates(
                    end_dates=season_end_dates,
                    anchor_label=None,
                    skip_failed=True,
                    verbose=True,
                )

                seasonal_results[season] = season_results

                season_out_dir = out_dir / f"generic_{season}_start"
                season_out_dir.mkdir(parents=True, exist_ok=True)

                season_prefix = (
                    f"{region}_{varname}_generic_{season}_start"
                )

                season_results["nrmse_by_end_date"].to_netcdf(
                    season_out_dir / f"{season_prefix}_nrmse_by_end_date.nc"
                )
                season_results["rmse_by_end_date"].to_netcdf(
                    season_out_dir / f"{season_prefix}_rmse_by_end_date.nc"
                )
                season_results["squared_error_by_end_date"].to_netcdf(
                    season_out_dir / f"{season_prefix}_squared_error_by_end_date.nc"
                )

                save_directional_outputs(
                    season_results,
                    season_out_dir,
                    season_prefix,
                )
                save_summary_csv(
                    season_results,
                    season_out_dir / f"{season_prefix}_skill_by_lag.csv",
                )

            if not seasonal_results:
                raise RuntimeError(
                    "No GRC-aligned seasonal persistence cases were evaluated."
                )

            results = average_seasonal_average_results(
                seasonal_results, persistence_type=args.persistence_type
            )

            # Keep the historical generic-all-seasons filename prefix.
            run_label = "generic_all_seasons"
            title = (
                f"{region}: {varname} {args.persistence_type} persistence\n"
                "Exact GRC-aligned Jan/Apr/Jul/Oct hindcast cases"
            )

            prefix = f"{region}_{varname}_{run_label}"
            save_seasonal_average_components(
                averaged_results=results,
                out_dir=out_dir,
                prefix=prefix,
            )
            save_all_seasons_rmse_by_end_date_and_year(
                seasonal_results=seasonal_results,
                out_dir=out_dir,
                prefix=prefix,
            )

        prefix = f"{region}_{varname}_{run_label}"

        if "nrmse_by_end_date" in results:
            results["nrmse_by_end_date"].to_netcdf(
                out_dir / f"{prefix}_nrmse_by_end_date.nc"
            )
        if "rmse_by_end_date" in results:
            results["rmse_by_end_date"].to_netcdf(
                out_dir / f"{prefix}_rmse_by_end_date.nc"
            )
        if "squared_error_by_end_date" in results:
            results["squared_error_by_end_date"].to_netcdf(
                out_dir / f"{prefix}_squared_error_by_end_date.nc"
            )

        save_directional_outputs(results, out_dir, prefix)

        summary_csv = out_dir / f"{prefix}_skill_by_lag.csv"
        if args.mode == "generic-all-seasons":
            save_all_seasons_summary_csv(
                seasonal_results=seasonal_results,
                averaged_results=results,
                out_csv=summary_csv,
            )

            directional_group_csv = out_dir / (
                f"{prefix}_directional_skill_by_group_and_lag.csv"
            )
            save_grc_aligned_directional_summary_by_season(
                results=results,
                mapping=grc_mapping,
                out_csv=directional_group_csv,
            )
            print(
                "Saved GRC-aligned directional group summary to: "
                f"{directional_group_csv}"
            )
        else:
            save_summary_csv(results, summary_csv)

        plot_mean_nrmse(
            results,
            out_dir / f"{prefix}_mean_nrmse_by_lag.png",
            title=title,
        )
        plot_directional_hit_rate(
            results,
            out_dir / f"{prefix}_directional_hit_rate_by_lag.png",
            title=title,
        )

        failures_path = out_dir / f"{prefix}_failures.csv"
        save_failures(results, failures_path)

        print(f"Saved summary CSV to: {summary_csv}")
        print("Done.")

    finally:
        ds.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Create only the paper figures derived from create_all_fcst_fig.py for the
third draft.

Outputs:
    - figure3a_all_regions_SPEI3_overall_msess_vs_dp_by_week.png
    - figure3b_all_regions_SPEI3_overall_nrmse_by_region.png
    - figure8_all_regions_SPEI3_skill_over_time.png
    - figure9_all_regions_SPEI3_rainiest_vs_driest_mean_nrmse_vs_dp.png

The script saves PNG only. DPI and output directory are configurable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from matplotlib.lines import Line2D
from scipy.stats import t as student_t
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import FINAL_GRC_FORECAST_ROOT, PAPER_FIGURES_ROOT, RESULTS_ROOT, result_input_path



# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
DEFAULT_FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT
DEFAULT_BASE_DIR = REPO_ROOT
DEFAULT_DP_ROOT = result_input_path("persistence_baselines", "damped")
DEFAULT_SELECTION_CSV = RESULTS_ROOT / "climatology" / "regional_driest_rainiest_3month_periods.csv"
DEFAULT_OUTPUT_DIR = PAPER_FIGURES_ROOT
DEFAULT_COLOR_CONFIG = DEFAULT_BASE_DIR / "src" / "configs" / "region_colors.yaml"

REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

SEASON_INFO = {1: "Jan", 4: "Apr", 7: "Jul", 10: "Oct"}
SEASON_CODE_TO_MONTH = {"JFM": 1, "AMJ": 4, "JAS": 7, "OND": 10}
SEASON_CODE_TO_LABEL = {
    "JFM": "Jan Forecast Starts",
    "AMJ": "Apr Forecast Starts",
    "JAS": "Jul Forecast Starts",
    "OND": "Oct Forecast Starts",
}

DP_COLOR = "#4D4D4D"
BETTER_COLOR = "red"
WORSE_COLOR = "blue"
BETTER_MARKER = "*"
WORSE_MARKER = "X"
FDR_ALPHA = 0.05

REGION_ABBREVIATIONS = {
    "san_joaquin": "SJ",
    "rio_grande_elephant_butte": "RGEB",
    "puget_sound": "PS",
    "white_yampa": "WY",
    "smoky_hill": "SH",
}

# typography
AXIS_LABEL_SIZE = 17
AXIS_LABEL_WEIGHT = "bold"
TICK_LABEL_SIZE = 13
SUBPLOT_TITLE_SIZE = 18
SUBPLOT_TITLE_SIZE_SMALL = 16
SUBPLOT_TITLE_WEIGHT = "bold"
LEGEND_SIZE = 15
PANEL_LABEL_SIZE = 20


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Create third-draft paper figures from create_all_fcst_fig workflow."
    )
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--dp-root", type=Path, default=DEFAULT_DP_ROOT)
    parser.add_argument("--selection-csv", type=Path, default=DEFAULT_SELECTION_CSV)
    parser.add_argument("--color-config", type=Path, default=DEFAULT_COLOR_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--variable", type=str, default="SPEI3")
    parser.add_argument("--n-lags", type=int, default=13)
    return parser.parse_args()


def open_nc_dataset(path, **kwargs):
    return xr.open_dataset(path, engine="h5netcdf", cache=False, **kwargs)


def load_region_style(color_config_path: Path):
    with open(color_config_path, "r") as f:
        cfg = yaml.safe_load(f)
    region_colors = {
        region: cfg["regions"][region]["color"] for region in REGIONS
    }
    region_labels = {
        region: cfg["regions"][region]["label"] for region in REGIONS
    }
    return region_colors, region_labels


def benjamini_hochberg(p_values, alpha=FDR_ALPHA):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    reject = np.zeros(p_values.shape, dtype=bool)

    valid = np.isfinite(p_values)
    p = p_values[valid]
    m = p.size
    if m == 0:
        return adjusted, reject

    order = np.argsort(p)
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=float)

    ranked_adjusted = ranked * m / ranks
    ranked_adjusted = np.minimum.accumulate(ranked_adjusted[::-1])[::-1]
    ranked_adjusted = np.clip(ranked_adjusted, 0.0, 1.0)

    adjusted_valid = np.empty(m, dtype=float)
    adjusted_valid[order] = ranked_adjusted
    adjusted[valid] = adjusted_valid
    reject[valid] = adjusted_valid <= alpha
    return adjusted, reject


def _paired_t_pvalue(mean_diff, se_diff, n):
    if n < 2 or not np.isfinite(mean_diff) or not np.isfinite(se_diff):
        return np.nan
    if se_diff == 0:
        return 0.0 if mean_diff != 0 else 1.0
    t_stat = mean_diff / se_diff
    return float(2.0 * student_t.sf(abs(t_stat), df=n - 1))


def paired_difference_summary(model_values, dp_values, ci_multiplier=1.96):
    model_values = np.asarray(model_values, dtype=float)
    dp_values = np.asarray(dp_values, dtype=float)

    valid = np.isfinite(model_values) & np.isfinite(dp_values)
    n = int(valid.sum())

    out = {
        "n": n,
        "mean_diff": np.nan,
        "se_diff": np.nan,
        "lower_ci": np.nan,
        "upper_ci": np.nan,
        "p_value": np.nan,
        "q_value": np.nan,
        "better": False,
        "worse": False,
    }
    if n < 2:
        return out

    diff = np.square(dp_values[valid]) - np.square(model_values[valid])
    mean_diff = float(diff.mean())
    se_diff = float(diff.std(ddof=1) / np.sqrt(n))
    lower = mean_diff - ci_multiplier * se_diff
    upper = mean_diff + ci_multiplier * se_diff
    p_value = _paired_t_pvalue(mean_diff, se_diff, n)

    out.update(
        {
            "mean_diff": mean_diff,
            "se_diff": se_diff,
            "lower_ci": lower,
            "upper_ci": upper,
            "p_value": p_value,
        }
    )
    return out


def apply_bh_to_summaries(summaries, alpha=FDR_ALPHA):
    if not summaries:
        return summaries
    q_values, reject = benjamini_hochberg(
        [sig.get("p_value", np.nan) for sig in summaries], alpha=alpha
    )
    for sig, q_value, is_sig in zip(summaries, q_values, reject):
        sig["q_value"] = q_value
        sig["better"] = bool(is_sig and sig["mean_diff"] > 0)
        sig["worse"] = bool(is_sig and sig["mean_diff"] < 0)
    return summaries


def significance_text(sig):
    if sig["better"]:
        return "Significantly better than DP"
    if sig["worse"]:
        return "Significantly worse than DP"
    return "Not significantly different from DP"


def msess_vs_dp(model_nrmse, dp_nrmse, axis=None):
    model = np.asarray(model_nrmse, dtype=float)
    dp = np.asarray(dp_nrmse, dtype=float)
    valid = np.isfinite(model) & np.isfinite(dp)
    model_sq = np.where(valid, model**2, np.nan)
    dp_sq = np.where(valid, dp**2, np.nan)
    model_mse = np.nanmean(model_sq, axis=axis)
    dp_mse = np.nanmean(dp_sq, axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = 1.0 - (model_mse / dp_mse)
    if np.ndim(score) == 0:
        return float(score) if np.isfinite(score) else np.nan
    return score


def get_summary_path(summary_root: Path, region: str, variable="SPEI3"):
    return (
        Path(summary_root)
        / region
        / "errors"
        / variable
        / "forecast_summary_by_start_and_lag.nc"
    )


def open_ensemble_mean_summary(summary_root: Path, region: str, variable="SPEI3"):
    path = get_summary_path(summary_root, region, variable)
    if not path.exists():
        raise FileNotFoundError(f"Could not find:\n{path}")

    ds = open_nc_dataset(path)
    if "rollout_week" in ds.dims and "lag" not in ds.dims:
        ds = ds.rename({"rollout_week": "lag"})

    nrmse_alias = f"{variable}_nRMSE"
    fcst_alias = f"{variable}_forecast_mean"
    gt_name = f"{variable}_ground_truth_mean"
    ensemble_fcst_name = f"{variable}_ensemble_mean_forecast_mean"

    if "ensemble_mean_RMSE" not in ds:
        ds.close()
        raise KeyError(f"Missing ensemble_mean_RMSE in {path}")
    if gt_name not in ds:
        ds.close()
        raise KeyError(f"Missing {gt_name} in {path}")
    if ensemble_fcst_name not in ds:
        ds.close()
        raise KeyError(f"Missing {ensemble_fcst_name} in {path}")

    ds[nrmse_alias] = ds["ensemble_mean_RMSE"]
    ds[fcst_alias] = ds[ensemble_fcst_name]
    return ds, path


def get_forecast_specific_dp_scores(
    region,
    forecast_dates,
    variable="SPEI3",
    n_lags=13,
    dp_root=DEFAULT_DP_ROOT,
    max_match_days=14,
):
    forecast_dates = pd.to_datetime(np.asarray(forecast_dates))
    season_name_map = {1: "jan01", 4: "apr01", 7: "jul01", 10: "oct01"}

    dp_scores = np.full(len(forecast_dates), np.nan, dtype=float)
    dp_mse_scores = np.full(len(forecast_dates), np.nan, dtype=float)
    matched_dp_init_dates = np.full(
        len(forecast_dates), np.datetime64("NaT"), dtype="datetime64[ns]"
    )

    for month, season_name in season_name_map.items():
        model_indices = np.where(forecast_dates.month == month)[0]
        if len(model_indices) == 0:
            continue

        dp_path = (
            Path(dp_root)
            / region
            / variable
            / "generic_all_seasons_average"
            / f"generic_{season_name}_start"
            / f"{region}_{variable}_generic_{season_name}_start_nrmse_by_end_date.nc"
        )
        if not dp_path.exists():
            raise FileNotFoundError(f"Could not find DP file:\n{dp_path}")

        dp_ds = open_nc_dataset(dp_path)
        dp_var = f"{variable}_damped_persistence_nRMSE"
        if dp_var not in dp_ds:
            dp_ds.close()
            raise KeyError(f"Missing '{dp_var}' in:\n{dp_path}")
        if "init_date" not in dp_ds.coords:
            dp_ds.close()
            raise KeyError(f"Missing 'init_date' coordinate in:\n{dp_path}")

        dp_curves = dp_ds[dp_var].sel(lag=slice(1, n_lags)).values
        dp_curve_means = np.nanmean(dp_curves, axis=1)
        dp_curve_mses = np.nanmean(dp_curves**2, axis=1)
        dp_init_dates = pd.to_datetime(np.asarray(dp_ds["init_date"].values))

        for model_idx in model_indices:
            model_date = forecast_dates[model_idx]
            day_differences = np.abs((dp_init_dates - model_date).days)
            nearest_row = int(np.argmin(day_differences))
            nearest_difference = day_differences[nearest_row]
            if nearest_difference > max_match_days:
                print(
                    f"WARNING: {region} model start {model_date:%Y-%m-%d} matched "
                    f"to DP init {dp_init_dates[nearest_row]:%Y-%m-%d} "
                    f"({nearest_difference} days apart); leaving as NaN."
                )
                continue

            dp_scores[model_idx] = dp_curve_means[nearest_row]
            dp_mse_scores[model_idx] = dp_curve_mses[nearest_row]
            matched_dp_init_dates[model_idx] = dp_init_dates[nearest_row].to_datetime64()

        dp_ds.close()

    return pd.DataFrame(
        {
            "forecast_start_date": forecast_dates,
            "dp_mean_nrmse": dp_scores,
            "dp_mean_mse": dp_mse_scores,
            "matched_dp_init_date": matched_dp_init_dates,
        }
    )


def get_forecast_specific_dp_rmse_matrix(
    region,
    forecast_dates,
    variable="SPEI3",
    n_lags=13,
    dp_root=DEFAULT_DP_ROOT,
    max_match_days=14,
):
    forecast_dates = pd.to_datetime(np.asarray(forecast_dates))
    season_name_map = {1: "jan01", 4: "apr01", 7: "jul01", 10: "oct01"}

    dp_rmse = np.full((len(forecast_dates), n_lags), np.nan, dtype=float)
    matched_dp_init_dates = np.full(
        len(forecast_dates), np.datetime64("NaT"), dtype="datetime64[ns]"
    )

    for month, season_name in season_name_map.items():
        model_indices = np.where(forecast_dates.month == month)[0]
        if len(model_indices) == 0:
            continue

        dp_path = (
            Path(dp_root)
            / region
            / variable
            / "generic_all_seasons_average"
            / f"generic_{season_name}_start"
            / f"{region}_{variable}_generic_{season_name}_start_nrmse_by_end_date.nc"
        )
        if not dp_path.exists():
            raise FileNotFoundError(f"Could not find DP file:\n{dp_path}")

        dp_ds = open_nc_dataset(dp_path)
        dp_var = f"{variable}_damped_persistence_nRMSE"
        if dp_var not in dp_ds:
            dp_ds.close()
            raise KeyError(f"Missing '{dp_var}' in:\n{dp_path}")
        if "init_date" not in dp_ds.coords:
            dp_ds.close()
            raise KeyError(f"Missing 'init_date' coordinate in:\n{dp_path}")

        dp_curves = dp_ds[dp_var].sel(lag=slice(1, n_lags)).values
        dp_init_dates = pd.to_datetime(np.asarray(dp_ds["init_date"].values))

        for model_idx in model_indices:
            model_date = forecast_dates[model_idx]
            day_differences = np.abs((dp_init_dates - model_date).days)
            nearest_row = int(np.argmin(day_differences))
            nearest_difference = day_differences[nearest_row]
            if nearest_difference > max_match_days:
                print(
                    f"WARNING: {region} model start {model_date:%Y-%m-%d} matched "
                    f"to DP init {dp_init_dates[nearest_row]:%Y-%m-%d} "
                    f"({nearest_difference} days apart); leaving as NaN."
                )
                continue

            dp_rmse[model_idx, :] = dp_curves[nearest_row, :]
            matched_dp_init_dates[model_idx] = dp_init_dates[nearest_row].to_datetime64()

        dp_ds.close()

    return dp_rmse, matched_dp_init_dates


def build_per_forecast_model_and_dp_scores(
    region,
    summary_root,
    variable="SPEI3",
    n_lags=13,
    dp_root=DEFAULT_DP_ROOT,
):
    ds, nc_path = open_ensemble_mean_summary(summary_root, region, variable)
    nrmse_name = f"{variable}_nRMSE"
    if nrmse_name not in ds:
        ds.close()
        raise KeyError(f"Missing {nrmse_name} in {nc_path}")

    ds_plot = ds.sel(lag=slice(1, n_lags))
    forecast_dates = pd.to_datetime(np.asarray(ds_plot["forecast_start_date"].values))
    model_mean_nrmse = ds_plot[nrmse_name].mean(dim="lag", skipna=True).values
    model_mean_mse = ((ds_plot[nrmse_name] ** 2).mean(dim="lag", skipna=True)).values
    ds.close()

    dp_scores_df = get_forecast_specific_dp_scores(
        region=region,
        forecast_dates=forecast_dates,
        variable=variable,
        n_lags=n_lags,
        dp_root=dp_root,
    )

    out = pd.DataFrame(
        {
            "forecast_start_date": forecast_dates,
            "model_mean_nrmse": model_mean_nrmse,
            "model_mean_mse": model_mean_mse,
        }
    )
    out = out.merge(dp_scores_df, on="forecast_start_date", how="left")
    out["month"] = out["forecast_start_date"].dt.month
    out["year"] = out["forecast_start_date"].dt.year
    return out.sort_values("forecast_start_date").reset_index(drop=True)


def compute_paired_significance_flags(
    model_rmse_matrix,
    dp_rmse_matrix,
    ci_multiplier=1.96,
    fdr_alpha=FDR_ALPHA,
):
    n_lags = model_rmse_matrix.shape[1]
    mean_diff = np.full(n_lags, np.nan, dtype=float)
    se_diff = np.full(n_lags, np.nan, dtype=float)
    lower_ci = np.full(n_lags, np.nan, dtype=float)
    upper_ci = np.full(n_lags, np.nan, dtype=float)
    p_value = np.full(n_lags, np.nan, dtype=float)
    n_pairs = np.full(n_lags, 0, dtype=int)

    for i in range(n_lags):
        valid = np.isfinite(model_rmse_matrix[:, i]) & np.isfinite(dp_rmse_matrix[:, i])
        n = int(valid.sum())
        n_pairs[i] = n
        if n < 2:
            continue
        diff = np.square(dp_rmse_matrix[valid, i]) - np.square(model_rmse_matrix[valid, i])
        mean_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / np.sqrt(n))
        mean_diff[i] = mean_d
        se_diff[i] = se_d
        lower_ci[i] = mean_d - ci_multiplier * se_d
        upper_ci[i] = mean_d + ci_multiplier * se_d
        p_value[i] = _paired_t_pvalue(mean_d, se_d, n)

    q_value, reject = benjamini_hochberg(p_value, alpha=fdr_alpha)
    better_flag = reject & (mean_diff > 0)
    worse_flag = reject & (mean_diff < 0)

    return {
        "mean_diff": mean_diff,
        "se_diff": se_diff,
        "lower_ci": lower_ci,
        "upper_ci": upper_ci,
        "p_value": p_value,
        "q_value": q_value,
        "n_pairs": n_pairs,
        "better_flag": better_flag,
        "worse_flag": worse_flag,
    }


def add_panel_label(ax, label, fontsize=PANEL_LABEL_SIZE):
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=fontsize,
        fontweight="bold",
    )


# -----------------------------------------------------------------------------
# Figure builders
# -----------------------------------------------------------------------------
def make_figure3a_overall_msess_summary(
    *,
    regions,
    summary_root,
    output_dir,
    region_colors,
    variable="SPEI3",
    n_lags=13,
    dpi=400,
    dp_root=DEFAULT_DP_ROOT,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    weeks = np.arange(1, n_lags + 1)

    region_curves = []
    for region in regions:
        ds, _ = open_ensemble_mean_summary(summary_root, region, variable)
        nrmse_name = f"{variable}_nRMSE"
        ds_plot = ds.sel(lag=slice(1, n_lags))
        model_rmse_matrix = ds_plot[nrmse_name].values
        forecast_dates = pd.to_datetime(np.asarray(ds_plot["forecast_start_date"].values))
        dp_rmse_matrix, _ = get_forecast_specific_dp_rmse_matrix(
            region=region,
            forecast_dates=forecast_dates,
            variable=variable,
            n_lags=n_lags,
            dp_root=dp_root,
        )
        msess_curve = msess_vs_dp(model_rmse_matrix, dp_rmse_matrix, axis=0)
        region_curves.append((region, msess_curve))
        ds.close()

    stacked = np.vstack([curve for _, curve in region_curves])
    mean_curve = np.nanmean(stacked, axis=0)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    for region, curve in region_curves:
        ax.plot(
            weeks,
            curve,
            color=region_colors[region],
            marker="o",
            linestyle="--",
            linewidth=2.0,
            markersize=5,
            label=REGION_ABBREVIATIONS.get(region, region),
            zorder=2,
        )

    ax.plot(
        weeks,
        mean_curve,
        color="black",
        linewidth=3.0,
        marker="o",
        markersize=6,
        label="Mean",
        zorder=5,
    )

    ax.axhline(0, linestyle="--", linewidth=1.2, color=DP_COLOR, alpha=0.8, zorder=0)
    ax.set_xlim(1, n_lags)
    ax.set_xticks(weeks)
    ax.grid(alpha=0.3)
    ax.set_xlabel("Forecast week", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT)
    ax.set_ylabel(r"$\mathrm{MSESS}_{\mathrm{DP}}$", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=0.95,
        ncol=2,
        fontsize=11,
        loc="upper right",
    )

    fig.tight_layout()
    fig_path = output_dir / "figure3a_all_regions_SPEI3_overall_msess_vs_dp_by_week.png"
    fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")
    print("Figure 3a paper statistics:")
    print(f"  Mean MSESS_DP across regions and weeks: {float(np.nanmean(mean_curve)):+.4f}")
    for region, curve in region_curves:
        print(f"  {REGION_ABBREVIATIONS.get(region, region)} mean MSESS_DP: {float(np.nanmean(curve)):+.4f}")
    return fig_path


def make_figure3b_overall_nrmse_subplots(
    *,
    regions,
    summary_root,
    output_dir,
    region_colors,
    region_labels,
    variable="SPEI3",
    n_lags=13,
    dpi=400,
    dp_root=DEFAULT_DP_ROOT,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    weeks = np.arange(1, n_lags + 1)
    panel_labels = ["a", "b", "c", "d", "e"]

    region_data = {}
    for region in regions:
        ds, _ = open_ensemble_mean_summary(summary_root, region, variable)
        nrmse_name = f"{variable}_nRMSE"
        ds_plot = ds.sel(lag=slice(1, n_lags))
        model_rmse_matrix = ds_plot[nrmse_name].values
        forecast_dates = pd.to_datetime(np.asarray(ds_plot["forecast_start_date"].values))
        dp_rmse_matrix, _ = get_forecast_specific_dp_rmse_matrix(
            region=region,
            forecast_dates=forecast_dates,
            variable=variable,
            n_lags=n_lags,
            dp_root=dp_root,
        )

        model_mean_curve = np.nanmean(model_rmse_matrix, axis=0)
        dp_mean_curve = np.nanmean(dp_rmse_matrix, axis=0)
        region_data[region] = {
            "model_mean_curve": model_mean_curve,
            "dp_mean_curve": dp_mean_curve,
            "sig": compute_paired_significance_flags(model_rmse_matrix, dp_rmse_matrix),
            "model_mean": float(np.nanmean(model_mean_curve)),
            "dp_mean": float(np.nanmean(dp_mean_curve)),
            "msess_dp": msess_vs_dp(model_rmse_matrix, dp_rmse_matrix),
        }
        ds.close()

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.4), sharex=True, sharey=True)
    axes = axes.flatten()
    marker_y = 1.04

    for idx, (ax, region) in enumerate(zip(axes, regions)):
        model_mean_curve = region_data[region]["model_mean_curve"]
        dp_mean_curve = region_data[region]["dp_mean_curve"]
        sig = region_data[region]["sig"]

        ax.plot(
            weeks,
            model_mean_curve,
            color=region_colors[region],
            marker="o",
            linewidth=2.4,
            markersize=4.8,
            label="GRC",
        )
        ax.plot(
            weeks,
            dp_mean_curve,
            color=DP_COLOR,
            marker="o",
            linewidth=2.2,
            markersize=4.8,
            linestyle="--",
            label="DP",
        )

        for i, week in enumerate(weeks):
            if sig["better_flag"][i]:
                ax.plot(
                    week, marker_y, marker=BETTER_MARKER, color=BETTER_COLOR,
                    markersize=12, linestyle="None", zorder=6,
                )
            elif sig["worse_flag"][i]:
                ax.plot(
                    week, marker_y, marker=WORSE_MARKER, color=WORSE_COLOR,
                    markersize=9, linestyle="None", zorder=6,
                )

        ax.set_xlim(1, n_lags)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(weeks)
        ax.set_yticks(np.arange(0, 1.11, 0.2))
        ax.axhline(0, color="0.45", linestyle="--", linewidth=1.2, zorder=0)
        ax.axhline(1, color="0.45", linestyle="--", linewidth=1.2, zorder=0)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        add_panel_label(ax, panel_labels[idx], fontsize=18)
        ax.set_title(
            region_labels[region],
            fontsize=SUBPLOT_TITLE_SIZE_SMALL,
            fontweight=SUBPLOT_TITLE_WEIGHT,
            pad=10,
        )

    # Puget Sound is the top-right panel with no subplot beneath it, so retain
    # its x-axis tick labels even though the axes use sharex=True.
    axes[2].tick_params(labelbottom=True)

    # Use the otherwise-empty sixth panel for the full legend.
    axes[-1].axis("off")
    legend_handles = [
        Line2D([0], [0], color="black", marker="o", linewidth=2.4, label="GRC"),
        Line2D([0], [0], color=DP_COLOR, marker="o", linestyle="--", linewidth=2.2, label="DP"),
        Line2D([0], [0], color=BETTER_COLOR, marker=BETTER_MARKER, linestyle="None", markersize=12, label="Significantly better than DP"),
        Line2D([0], [0], color=WORSE_COLOR, marker=WORSE_MARKER, linestyle="None", markersize=9, label="Significantly worse than DP"),
    ]
    axes[-1].legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=0.95,
        fontsize=12,
    )

    fig.supxlabel(
        "Forecast week",
        fontsize=AXIS_LABEL_SIZE,
        fontweight=AXIS_LABEL_WEIGHT,
        y=0.075,
    )
    fig.supylabel(
        r"Mean SPEI$_3$ nRMSE",
        fontsize=AXIS_LABEL_SIZE,
        fontweight=AXIS_LABEL_WEIGHT,
        x=0.065,
    )
    fig.tight_layout(rect=[0.07, 0.09, 1, 0.99])

    fig_path = output_dir / "figure3b_all_regions_SPEI3_overall_nrmse_by_region.png"
    fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")
    print("Figure 3b paper statistics:")
    for region in regions:
        stats = region_data[region]
        n_better = int(np.sum(stats["sig"]["better_flag"]))
        n_worse = int(np.sum(stats["sig"]["worse_flag"]))
        print(
            f"  {REGION_ABBREVIATIONS.get(region, region)}: "
            f"GRC nRMSE={stats['model_mean']:.4f}, "
            f"DP nRMSE={stats['dp_mean']:.4f}, "
            f"MSESS_DP={stats['msess_dp']:+.4f}, "
            f"significant-better weeks={n_better}, significant-worse weeks={n_worse}"
        )
    return fig_path

def make_figure8_skill_over_time(
    *,
    regions,
    summary_root,
    output_dir,
    variable="SPEI3",
    n_lags=13,
    dpi=400,
    dp_root=DEFAULT_DP_ROOT,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_frames = []

    for region in regions:
        score_df = build_per_forecast_model_and_dp_scores(
            region=region,
            summary_root=summary_root,
            variable=variable,
            n_lags=n_lags,
            dp_root=dp_root,
        )
        region_df = score_df[
            [
                "forecast_start_date",
                "model_mean_nrmse",
                "dp_mean_nrmse",
                "model_mean_mse",
                "dp_mean_mse",
            ]
        ].copy()
        region_df["region"] = region
        raw_frames.append(region_df)

    all_regions_raw = pd.concat(raw_frames, ignore_index=True)
    paired_by_date = (
        all_regions_raw.groupby("forecast_start_date", as_index=False)
        .agg(
            model_mean_nrmse=("model_mean_nrmse", "mean"),
            dp_mean_nrmse=("dp_mean_nrmse", "mean"),
            model_mean_mse=("model_mean_mse", "mean"),
            dp_mean_mse=("dp_mean_mse", "mean"),
        )
        .sort_values("forecast_start_date")
        .reset_index(drop=True)
    )

    paired_by_date["model_rolling_12"] = paired_by_date["model_mean_nrmse"].rolling(12, min_periods=12).mean()
    paired_by_date["dp_rolling_12"] = paired_by_date["dp_mean_nrmse"].rolling(12, min_periods=12).mean()
    paired_by_date["model_mse_rolling_12"] = paired_by_date["model_mean_mse"].rolling(12, min_periods=12).mean()
    paired_by_date["dp_mse_rolling_12"] = paired_by_date["dp_mean_mse"].rolling(12, min_periods=12).mean()
    paired_by_date["msess_dp_rolling_12"] = 1.0 - paired_by_date["model_mse_rolling_12"] / paired_by_date["dp_mse_rolling_12"]

    paired_by_date["significantly_better"] = False
    paired_by_date["significantly_worse"] = False

    rolling_sig_indices = []
    rolling_sig_summaries = []
    for i in range(11, len(paired_by_date)):
        window = paired_by_date.iloc[i - 11 : i + 1]
        rolling_sig_indices.append(i)
        rolling_sig_summaries.append(
            paired_difference_summary(window["model_mean_nrmse"].values, window["dp_mean_nrmse"].values)
        )
    apply_bh_to_summaries(rolling_sig_summaries, alpha=FDR_ALPHA)
    for i, sig in zip(rolling_sig_indices, rolling_sig_summaries):
        paired_by_date.loc[i, "significantly_better"] = sig["better"]
        paired_by_date.loc[i, "significantly_worse"] = sig["worse"]

    plot_df = paired_by_date.dropna(subset=["model_rolling_12", "dp_rolling_12"]).copy()
    years = plot_df["forecast_start_date"].dt.year
    unique_years = np.sort(years.unique())
    tick_years = unique_years[::2] if len(unique_years) > 14 else unique_years
    tick_dates = pd.to_datetime([f"{year}-01-01" for year in tick_years])

    fig, axes = plt.subplots(2, 1, figsize=(11.4, 8.8), sharex=True)
    ax1, ax2 = axes

    line1, = ax1.plot(plot_df["forecast_start_date"], plot_df["model_rolling_12"], color="black", marker="o", linewidth=2.4, markersize=4.5, label="GRC")
    line2, = ax1.plot(plot_df["forecast_start_date"], plot_df["dp_rolling_12"], color=DP_COLOR, marker="o", linewidth=2.4, markersize=4.5, linestyle="--", label="DP")

    finite = np.concatenate([plot_df["model_rolling_12"].values, plot_df["dp_rolling_12"].values])
    finite = finite[np.isfinite(finite)]
    if len(finite):
        ymin, ymax = finite.min(), finite.max()
        yrange = ymax - ymin
        marker_y = ymax + (0.08 * yrange if yrange > 0 else 0.05)
        ax1.set_ylim(ymin - (0.05 * yrange if yrange > 0 else 0.05), ymax + (0.20 * yrange if yrange > 0 else 0.12))
        for _, row in plot_df.iterrows():
            if row["significantly_better"]:
                ax1.plot(row["forecast_start_date"], marker_y, marker=BETTER_MARKER, color=BETTER_COLOR, markersize=9, linestyle="None", zorder=6)
            elif row["significantly_worse"]:
                ax1.plot(row["forecast_start_date"], marker_y, marker=WORSE_MARKER, color=WORSE_COLOR, markersize=7, linestyle="None", zorder=6)

    ax1.grid(alpha=0.3)
    ax1.set_ylabel(r"Mean SPEI$_3$ nRMSE", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT)
    ax1.tick_params(labelsize=TICK_LABEL_SIZE)
    add_panel_label(ax1, "a", fontsize=18)

    ax2.plot(plot_df["forecast_start_date"], plot_df["msess_dp_rolling_12"], color="black", marker="o", linewidth=2.4, markersize=4.5)
    ax2.axhline(0, linestyle="--", linewidth=1.4, color=DP_COLOR, alpha=0.8, zorder=0)
    for _, row in plot_df.iterrows():
        if row["significantly_better"]:
            ax2.plot(row["forecast_start_date"], row["msess_dp_rolling_12"], marker=BETTER_MARKER, color=BETTER_COLOR, markersize=10, linestyle="None", zorder=6)
        elif row["significantly_worse"]:
            ax2.plot(row["forecast_start_date"], row["msess_dp_rolling_12"], marker=WORSE_MARKER, color=WORSE_COLOR, markersize=8, linestyle="None", zorder=6)

    ax2.grid(alpha=0.3)
    ax2.set_ylabel(r"$\mathbf{MSESS}_{\mathbf{DP}}$", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT)
    ax2.set_xlabel("Forecast start year", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT)
    ax2.tick_params(labelsize=TICK_LABEL_SIZE)
    ax2.set_xticks(tick_dates)
    ax2.set_xticklabels([str(year) for year in tick_years], rotation=45, ha="right")
    add_panel_label(ax2, "b", fontsize=18)

    ax1.legend(
        [line1, line2],
        ["GRC", "DP"],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.055),
        borderaxespad=0.8,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=0.95,
        fontsize=LEGEND_SIZE,
        ncol=2,
        handlelength=2.5,
        columnspacing=1.8,
    )

    fig.tight_layout(rect=[0, 0, 1, 1])
    fig_path = output_dir / "figure8_all_regions_SPEI3_skill_over_time.png"
    fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")
    print("Figure 8 paper statistics:")
    print(f"  Mean rolling GRC nRMSE: {plot_df['model_rolling_12'].mean():.4f}")
    print(f"  Mean rolling DP nRMSE:  {plot_df['dp_rolling_12'].mean():.4f}")
    print(f"  Mean rolling MSESS_DP:  {plot_df['msess_dp_rolling_12'].mean():+.4f}")
    print(f"  Minimum rolling MSESS_DP: {plot_df['msess_dp_rolling_12'].min():+.4f}")
    print(f"  Maximum rolling MSESS_DP: {plot_df['msess_dp_rolling_12'].max():+.4f}")
    print(f"  Significant-better rolling points: {int(plot_df['significantly_better'].sum())}")
    print(f"  Significant-worse rolling points:  {int(plot_df['significantly_worse'].sum())}")
    return fig_path


def make_figure9_rainiest_driest(
    *,
    regions,
    summary_root,
    output_dir,
    selection_csv,
    variable="SPEI3",
    n_lags=13,
    dpi=400,
    dp_root=DEFAULT_DP_ROOT,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    climatology_df = pd.read_csv(selection_csv)
    composite_results = {}

    for extreme_type in ["rainiest", "driest"]:
        region_model_curves = []
        region_dp_curves = []
        paired_model_matrices = []
        paired_dp_matrices = []
        paired_case_mean_model = []
        paired_case_mean_dp = []

        for region in regions:
            row = climatology_df.loc[climatology_df["region"] == region]
            if row.empty:
                raise ValueError(f"Region {region!r} not found in {selection_csv}")
            row = row.iloc[0]
            season_code = row[f"{extreme_type}_3_month_period"]
            season_month = SEASON_CODE_TO_MONTH[season_code]

            ds, _ = open_ensemble_mean_summary(summary_root, region, variable)
            nrmse_name = f"{variable}_nRMSE"
            ds_plot = ds.sel(lag=slice(1, n_lags))
            forecast_dates = pd.to_datetime(np.asarray(ds_plot["forecast_start_date"].values))
            season_indices = np.where(forecast_dates.month == season_month)[0]
            model_matrix = ds_plot[nrmse_name].isel(forecast_start_date=season_indices).values
            selected_dates = forecast_dates[season_indices]

            dp_matrix, _ = get_forecast_specific_dp_rmse_matrix(
                region=region,
                forecast_dates=selected_dates,
                variable=variable,
                n_lags=n_lags,
                dp_root=dp_root,
            )
            ds.close()

            region_model_curves.append(np.nanmean(model_matrix, axis=0))
            region_dp_curves.append(np.nanmean(dp_matrix, axis=0))
            paired_model_matrices.append(model_matrix)
            paired_dp_matrices.append(dp_matrix)
            paired_case_mean_model.extend(np.nanmean(model_matrix, axis=1).tolist())
            paired_case_mean_dp.extend(np.nanmean(dp_matrix, axis=1).tolist())

        region_model_curves = np.vstack(region_model_curves)
        region_dp_curves = np.vstack(region_dp_curves)
        model_curve = np.nanmean(region_model_curves, axis=0)
        dp_curve = np.nanmean(region_dp_curves, axis=0)
        pooled_model = np.vstack(paired_model_matrices)
        pooled_dp = np.vstack(paired_dp_matrices)

        weekly_sig = compute_paired_significance_flags(pooled_model, pooled_dp)
        overall_sig = paired_difference_summary(paired_case_mean_model, paired_case_mean_dp)

        composite_results[extreme_type] = {
            "model_curve": model_curve,
            "dp_curve": dp_curve,
            "weekly_significance": weekly_sig,
            "overall_significance": overall_sig,
            "model_mean": float(np.nanmean(model_curve)),
            "dp_mean": float(np.nanmean(dp_curve)),
            "msess_dp": msess_vs_dp(pooled_model, pooled_dp),
        }

    overall_summaries = [composite_results[key]["overall_significance"] for key in ["rainiest", "driest"]]
    apply_bh_to_summaries(overall_summaries, alpha=FDR_ALPHA)

    weeks = np.arange(1, n_lags + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), sharex=True, sharey=True)
    panel_order = [("rainiest", "a", "Rainiest"), ("driest", "b", "Driest")]

    all_vals = np.concatenate(
        [composite_results[key]["model_curve"] for key, _, _ in panel_order]
        + [composite_results[key]["dp_curve"] for key, _, _ in panel_order]
    )
    finite = all_vals[np.isfinite(all_vals)]
    if len(finite):
        ymin, ymax = finite.min(), finite.max()
        yrange = ymax - ymin
        lower = ymin - (0.05 * yrange if yrange > 0 else 0.05)
        upper = ymax + (0.22 * yrange if yrange > 0 else 0.12)
        marker_y = ymax + (0.10 * yrange if yrange > 0 else 0.06)
        y_limits = (lower, upper)
    else:
        marker_y = 0
        y_limits = None

    for ax, (key, panel_label, panel_title) in zip(axes, panel_order):
        result = composite_results[key]
        ax.plot(weeks, result["model_curve"], color="black", marker="o", linewidth=2.4, markersize=4.8, label="GRC")
        ax.plot(weeks, result["dp_curve"], color=DP_COLOR, marker="o", linewidth=2.4, markersize=4.8, linestyle="--", label="DP")

        sig = result["weekly_significance"]
        for i, week in enumerate(weeks):
            if sig["better_flag"][i]:
                ax.plot(week, marker_y, marker=BETTER_MARKER, color=BETTER_COLOR, markersize=12, linestyle="None", zorder=6)
            elif sig["worse_flag"][i]:
                ax.plot(week, marker_y, marker=WORSE_MARKER, color=WORSE_COLOR, markersize=9, linestyle="None", zorder=6)

        ax.set_xlim(1, n_lags)
        ax.set_xticks(weeks)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        ax.set_title(panel_title, fontsize=SUBPLOT_TITLE_SIZE, fontweight=SUBPLOT_TITLE_WEIGHT, pad=10)
        add_panel_label(ax, panel_label, fontsize=18)

    legend_handles = [
        Line2D([0], [0], color="black", marker="o", linewidth=2.4, label="GRC"),
        Line2D([0], [0], color=DP_COLOR, marker="o", linestyle="--", linewidth=2.4, label="DP"),
        Line2D([0], [0], color=BETTER_COLOR, marker=BETTER_MARKER, linestyle="None", markersize=12, label="Significantly better than DP"),
        Line2D([0], [0], color=WORSE_COLOR, marker=WORSE_MARKER, linestyle="None", markersize=9, label="Significantly worse than DP"),
    ]
    axes[1].legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=0.95,
        fontsize=11.5,
    )
    fig.supxlabel("Forecast week", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT, y=0.06)
    fig.supylabel(r"Mean SPEI$_3$ nRMSE", fontsize=AXIS_LABEL_SIZE, fontweight=AXIS_LABEL_WEIGHT, x=0.05)
    fig.tight_layout(rect=[0.05, 0.08, 1, 1])

    fig_path = output_dir / "figure9_all_regions_SPEI3_rainiest_vs_driest_mean_nrmse_vs_dp.png"
    fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")
    print("Figure 9 paper statistics:")
    for key, label in [("rainiest", "Rainiest"), ("driest", "Driest")]:
        result = composite_results[key]
        print(
            f"  {label}: GRC nRMSE={result['model_mean']:.4f}, "
            f"DP nRMSE={result['dp_mean']:.4f}, "
            f"MSESS_DP={result['msess_dp']:+.4f}, "
            f"{significance_text(result['overall_significance'])}"
        )
    return fig_path


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    region_colors, region_labels = load_region_style(args.color_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    make_figure3a_overall_msess_summary(
        regions=REGIONS,
        summary_root=args.forecast_root,
        output_dir=args.output_dir,
        region_colors=region_colors,
        variable=args.variable,
        n_lags=args.n_lags,
        dpi=args.dpi,
        dp_root=args.dp_root,
    )

    make_figure3b_overall_nrmse_subplots(
        regions=REGIONS,
        summary_root=args.forecast_root,
        output_dir=args.output_dir,
        region_colors=region_colors,
        region_labels=region_labels,
        variable=args.variable,
        n_lags=args.n_lags,
        dpi=args.dpi,
        dp_root=args.dp_root,
    )

    make_figure8_skill_over_time(
        regions=REGIONS,
        summary_root=args.forecast_root,
        output_dir=args.output_dir,
        variable=args.variable,
        n_lags=args.n_lags,
        dpi=args.dpi,
        dp_root=args.dp_root,
    )

    make_figure9_rainiest_driest(
        regions=REGIONS,
        summary_root=args.forecast_root,
        output_dir=args.output_dir,
        selection_csv=args.selection_csv,
        variable=args.variable,
        n_lags=args.n_lags,
        dpi=args.dpi,
        dp_root=args.dp_root,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()

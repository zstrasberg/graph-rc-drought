#!/usr/bin/env python3
"""
Fast version of the Seasonal SPEI3 Persistence and Forecast Performance figure.

Panels:
  (a) GRC nRMSE vs mean seasonal SPEI3 ACF
  (b) damped-persistence nRMSE vs mean seasonal SPEI3 ACF
  (c) GRC MSESS relative to damped persistence vs mean seasonal SPEI3 ACF

This version DOES NOT recalculate raw forecast errors from the large forecast
NetCDFs.

Instead it uses:
  * GRC nRMSE:
      forecasts_experiment11_final_for_paper/<region>/errors/SPEI3/
      forecast_summary_by_start_and_lag.nc
      (`ensemble_mean_RMSE`, computed in normalized model space)

  * DP nRMSE:
      results/damped_persistence_8km/<region>/SPEI3/
      generic_all_seasons_average/generic_<season>_start/
      *_nrmse_by_end_date.nc

  * MSESS relative to DP:
      GRC raw-space MSE from
      results/murphy_decomposition/murphy_case_level_metrics.csv
      (model == ensemble_mean), combined with existing DP raw RMSE files
      squared to obtain DP MSE.

Definition:
    MSESS_DP = 1 - MSE_GRC / MSE_DP

For MSESS, GRC and DP case-level MSEs are paired on:
    region, forecast_start_date, lead_week

and pooled within each region-season using n_valid_gridcells as weights.

Outputs:
    figures/paper/figure10_seasonal_acf_vs_forecast_performance.png
    figures/diagnostics/figure10/data/average_weekly_acf_by_region_and_season.csv
    figures/diagnostics/figure10/data/seasonal_nrmse_msess_vs_dp.csv
"""

from pathlib import Path
import sys
import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import xarray as xr
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import FINAL_GRC_FORECAST_ROOT, FIGURES_ROOT, PAPER_FIGURES_ROOT, RESULTS_ROOT, REFERENCE_RESULTS_ROOT



# =============================================================================
# Configuration
# =============================================================================

REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

SEASONS = {
    1: {
        "forecast_start": "Jan",
        "season": "JFM",
        "dp_label": "jan01",
        "acf_var": "acf_jan01",
        "acf_column": "jan_acf",
        "marker": "o",
    },
    4: {
        "forecast_start": "Apr",
        "season": "AMJ",
        "dp_label": "apr01",
        "acf_var": "acf_apr01",
        "acf_column": "apr_acf",
        "marker": "s",
    },
    7: {
        "forecast_start": "Jul",
        "season": "JAS",
        "dp_label": "jul01",
        "acf_var": "acf_jul01",
        "acf_column": "jul_acf",
        "marker": "^",
    },
    10: {
        "forecast_start": "Oct",
        "season": "OND",
        "dp_label": "oct01",
        "acf_var": "acf_oct01",
        "acf_column": "oct_acf",
        "marker": "D",
    },
}

REGION_SHORT_LABELS = {
    "san_joaquin": "SJ",
    "rio_grande_elephant_butte": "RGEB",
    "puget_sound": "PS",
    "white_yampa": "WY",
    "smoky_hill": "SH",
}

VARIABLE = "SPEI3"
N_LAGS = 13
MAX_MATCH_DAYS = 14
FIG_DPI = 400

FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT

DP_ROOT = (
    REFERENCE_RESULTS_ROOT
    / "persistence_baselines"
    / "damped"
)

MURPHY_CASE_CSV = (
    REFERENCE_RESULTS_ROOT
    / "murphy_decomposition"
    / "murphy_case_level_metrics.csv"
)

COLOR_CONFIG_PATH = (
    REPO_ROOT
    / "src"
    / "configs"
    / "region_colors.yaml"
)

OUTPUT_ROOT = FIGURES_ROOT / "diagnostics" / "figure10"

PAPER_OUTPUT_DIR = PAPER_FIGURES_ROOT
DATA_OUTPUT_DIR = OUTPUT_ROOT / "data"

ACF_CSV_PATH = (
    DATA_OUTPUT_DIR
    / "average_weekly_acf_by_region_and_season.csv"
)

SKILL_CSV_PATH = (
    DATA_OUTPUT_DIR
    / "seasonal_nrmse_msess_vs_dp.csv"
)

FIG_FILENAME = "figure10_seasonal_acf_vs_forecast_performance.png"
FIG_PATH = PAPER_OUTPUT_DIR / FIG_FILENAME


# =============================================================================
# Helpers
# =============================================================================

def open_nc(path):
    return xr.open_dataset(
        path,
        engine="h5netcdf",
        cache=False,
    )


def load_region_colors():
    with open(COLOR_CONFIG_PATH, "r") as f:
        color_cfg = yaml.safe_load(f)

    return {
        region: color_cfg["regions"][region]["color"]
        for region in REGIONS
    }


# =============================================================================
# Part 1: Seasonal ACF calculation
# =============================================================================

def find_acf_file(region_dir, region):
    expected = (
        region_dir
        / f"{region}_SPEI3_seasonal_acfs.nc"
    )

    if expected.exists():
        return expected

    matches = sorted(
        region_dir.glob("*SPEI3*seasonal_acfs*.nc")
    )

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"No seasonal ACF NetCDF found in:\n"
            f"{region_dir}"
        )

    raise RuntimeError(
        f"Multiple possible ACF files in {region_dir}:\n"
        + "\n".join(str(p) for p in matches)
    )


def spatial_mean_by_lag(da):
    spatial_dims = [
        dim for dim in da.dims
        if dim != "lag"
    ]

    return da.mean(
        dim=spatial_dims,
        skipna=True,
    )


def calculate_seasonal_acfs():
    rows = []

    for region in REGIONS:
        region_dir = (
            DP_ROOT
            / region
            / VARIABLE
            / "generic_all_seasons_average"
        )

        path = find_acf_file(
            region_dir,
            region,
        )

        print(f"Reading ACFs: {region}")

        with open_nc(path) as ds:
            lags = ds["lag"].values
            seasonal_means = {}

            for month, info in SEASONS.items():
                seasonal_means[month] = (
                    spatial_mean_by_lag(
                        ds[info["acf_var"]]
                    )
                    .values
                    .astype(float)
                )

            stacked = np.vstack(
                [
                    seasonal_means[m]
                    for m in [1, 4, 7, 10]
                ]
            )

            overall = np.nanmean(
                stacked,
                axis=0,
            )

            for i, lag in enumerate(lags):
                rows.append(
                    {
                        "region": region,
                        "week": int(lag),
                        "overall_acf": overall[i],
                        "jan_acf": seasonal_means[1][i],
                        "apr_acf": seasonal_means[4][i],
                        "jul_acf": seasonal_means[7][i],
                        "oct_acf": seasonal_means[10][i],
                    }
                )

    df = pd.DataFrame(rows)

    DATA_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        ACF_CSV_PATH,
        index=False,
        float_format="%.6f",
    )

    return df


# =============================================================================
# Part 2: GRC nRMSE
# =============================================================================

def load_grc_nrmse(region):
    path = (
        FORECAST_ROOT
        / region
        / "errors"
        / VARIABLE
        / "forecast_summary_by_start_and_lag.nc"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    ds = open_nc(path)

    try:
        if (
            "rollout_week" in ds.dims
            and "lag" not in ds.dims
        ):
            ds = ds.rename(
                {"rollout_week": "lag"}
            )

        if "ensemble_mean_RMSE" not in ds:
            raise KeyError(
                f"ensemble_mean_RMSE missing from {path}"
            )

        dates = pd.to_datetime(
            ds["forecast_start_date"].values
        )

        values = (
            ds["ensemble_mean_RMSE"]
            .sel(lag=slice(1, N_LAGS))
            .values
            .astype(float)
        )

        return dates, values

    finally:
        ds.close()


# =============================================================================
# Part 3: DP nRMSE
# =============================================================================

def get_dp_nrmse_matrix(
    region,
    forecast_dates,
    season_month,
):
    season_label = (
        SEASONS[season_month]["dp_label"]
    )

    path = (
        DP_ROOT
        / region
        / VARIABLE
        / "generic_all_seasons_average"
        / f"generic_{season_label}_start"
        / (
            f"{region}_{VARIABLE}_"
            f"generic_{season_label}_start_"
            "nrmse_by_end_date.nc"
        )
    )

    if not path.exists():
        raise FileNotFoundError(path)

    ds = open_nc(path)

    try:
        var_name = (
            f"{VARIABLE}_damped_persistence_nRMSE"
        )

        if var_name not in ds:
            raise KeyError(
                f"{var_name} missing from {path}; "
                f"found {list(ds.data_vars)}"
            )

        dp_dates = pd.to_datetime(
            ds["init_date"].values
        )

        curves = (
            ds[var_name]
            .sel(lag=slice(1, N_LAGS))
            .values
            .astype(float)
        )

        out = np.full(
            (len(forecast_dates), N_LAGS),
            np.nan,
            dtype=float,
        )

        for i, forecast_date in enumerate(
            forecast_dates
        ):
            differences = np.abs(
                (dp_dates - forecast_date).days
            )

            nearest = int(
                np.argmin(differences)
            )

            if differences[nearest] <= MAX_MATCH_DAYS:
                out[i, :] = curves[nearest, :]
            else:
                print(
                    f"WARNING: {region} "
                    f"{forecast_date:%Y-%m-%d}: "
                    f"nearest DP init is "
                    f"{differences[nearest]} days away"
                )

        return out

    finally:
        ds.close()


# =============================================================================
# Part 4: Seasonal MSESS from existing Murphy case-level CSV
# =============================================================================

def load_seasonal_msess():
    """
    Compute region-season MSESS without reopening large raw forecast grids.

    GRC raw-space MSE:
        results/murphy_decomposition/murphy_case_level_metrics.csv
        model == "ensemble_mean"

    DP raw-space MSE:
        existing seasonal rmse_by_end_date NetCDFs, squared to obtain MSE

    The DP cases are matched to the GRC forecast_start_date using init_date
    within MAX_MATCH_DAYS, then paired by lead week.

    Returns columns:
        region, month, MSESS_DP, GRC_raw_MSE, DP_raw_MSE
    """
    if not MURPHY_CASE_CSV.exists():
        raise FileNotFoundError(
            f"Missing Murphy case-level metrics:\n"
            f"{MURPHY_CASE_CSV}"
        )

    usecols = [
        "region",
        "model",
        "forecast_start_date",
        "lead_week",
        "n_valid_gridcells",
        "mse_forecast",
    ]

    print(
        "Reading existing GRC Murphy case-level MSE values..."
    )

    grc = pd.read_csv(
        MURPHY_CASE_CSV,
        usecols=usecols,
    )

    grc = grc.loc[
        (grc["model"] == "ensemble_mean")
        & grc["region"].isin(REGIONS)
        & grc["lead_week"].between(1, N_LAGS)
    ].copy()

    if grc.empty:
        raise ValueError(
            "No ensemble_mean rows found in "
            f"{MURPHY_CASE_CSV}"
        )

    grc["forecast_start_date"] = pd.to_datetime(
        grc["forecast_start_date"]
    )
    grc["month"] = grc["forecast_start_date"].dt.month

    rows = []

    for region in REGIONS:
        grc_region = grc.loc[
            grc["region"] == region
        ].copy()

        for month, info in SEASONS.items():
            g = grc_region.loc[
                grc_region["month"] == month
            ].copy()

            if g.empty:
                raise ValueError(
                    f"No GRC Murphy rows for {region}, month={month}"
                )

            # ---------------------------------------------------------
            # Load the existing DP raw RMSE file for this season.
            # ---------------------------------------------------------
            season_label = info["dp_label"]

            dp_path = (
                DP_ROOT
                / region
                / VARIABLE
                / "generic_all_seasons_average"
                / f"generic_{season_label}_start"
                / (
                    f"{region}_{VARIABLE}_generic_{season_label}_start_"
                    "rmse_by_end_date.nc"
                )
            )

            if not dp_path.exists():
                raise FileNotFoundError(dp_path)

            ds_dp = open_nc(dp_path)

            try:
                dp_var = (
                    f"{VARIABLE}_damped_persistence_RMSE"
                )

                if dp_var not in ds_dp:
                    raise KeyError(
                        f"{dp_var} missing from {dp_path}; "
                        f"found {list(ds_dp.data_vars)}"
                    )

                if "init_date" not in ds_dp.coords:
                    raise KeyError(
                        f"init_date missing from {dp_path}"
                    )

                dp_dates = pd.to_datetime(
                    ds_dp["init_date"].values
                )

                dp_rmse = (
                    ds_dp[dp_var]
                    .sel(lag=slice(1, N_LAGS))
                    .values
                    .astype(float)
                )

            finally:
                ds_dp.close()

            # ---------------------------------------------------------
            # Match each GRC forecast-start date to nearest DP init_date.
            # Then pair by lead week.
            # ---------------------------------------------------------
            dp_lookup = {}

            unique_grc_dates = (
                pd.DatetimeIndex(
                    g["forecast_start_date"].unique()
                )
                .sort_values()
            )

            for grc_date in unique_grc_dates:
                differences = np.abs(
                    (dp_dates - grc_date).days
                )

                nearest = int(
                    np.argmin(differences)
                )

                if differences[nearest] > MAX_MATCH_DAYS:
                    raise ValueError(
                        f"{region} {grc_date:%Y-%m-%d}: "
                        f"nearest DP init is "
                        f"{differences[nearest]} days away"
                    )

                dp_lookup[pd.Timestamp(grc_date)] = (
                    dp_rmse[nearest, :]
                )

            dp_mse_values = []

            for _, row in g.iterrows():
                date = pd.Timestamp(
                    row["forecast_start_date"]
                )
                lead = int(row["lead_week"])

                rmse = dp_lookup[date][lead - 1]
                dp_mse_values.append(
                    rmse ** 2
                    if np.isfinite(rmse)
                    else np.nan
                )

            g["dp_mse"] = dp_mse_values

            valid = (
                np.isfinite(g["mse_forecast"])
                & np.isfinite(g["dp_mse"])
                & np.isfinite(g["n_valid_gridcells"])
                & (g["n_valid_gridcells"] > 0)
            )

            g = g.loc[valid].copy()

            if g.empty:
                raise ValueError(
                    f"No paired GRC/DP MSE values for "
                    f"{region}, month={month}"
                )

            # Pool over case × lead × grid cell.
            weights = g["n_valid_gridcells"].to_numpy(
                dtype=float
            )

            grc_mse = float(
                np.average(
                    g["mse_forecast"].to_numpy(
                        dtype=float
                    ),
                    weights=weights,
                )
            )

            dp_mse = float(
                np.average(
                    g["dp_mse"].to_numpy(
                        dtype=float
                    ),
                    weights=weights,
                )
            )

            msess = (
                1.0 - grc_mse / dp_mse
                if dp_mse > 0
                else np.nan
            )

            rows.append(
                {
                    "region": region,
                    "month": int(month),
                    "GRC_raw_MSE": grc_mse,
                    "DP_raw_MSE": dp_mse,
                    "MSESS_DP": msess,
                    "n_paired_case_leads": len(g),
                    "n_pooled_gridcell_values": int(
                        weights.sum()
                    ),
                }
            )

    return pd.DataFrame(rows)


# =============================================================================
# Part 5: Assemble seasonal skill table
# =============================================================================

def calculate_seasonal_skill():
    msess_df = load_seasonal_msess()

    rows = []

    for region in REGIONS:
        print(
            f"Reading saved nRMSE values: {region}"
        )

        dates, grc_nrmse = load_grc_nrmse(
            region
        )

        for month, info in SEASONS.items():
            mask = dates.month == month
            season_dates = dates[mask]

            grc_matrix = (
                grc_nrmse[mask, :]
            )

            dp_matrix = get_dp_nrmse_matrix(
                region=region,
                forecast_dates=season_dates,
                season_month=month,
            )

            grc_mean_nrmse = float(
                np.nanmean(grc_matrix)
            )

            dp_mean_nrmse = float(
                np.nanmean(dp_matrix)
            )

            m = msess_df.loc[
                (msess_df["region"] == region)
                & (msess_df["month"] == month)
            ]

            if len(m) != 1:
                raise ValueError(
                    f"Expected one MSESS row for "
                    f"{region}, month={month}; found {len(m)}"
                )

            m = m.iloc[0]

            rows.append(
                {
                    "region": region,
                    "forecast_start": info[
                        "forecast_start"
                    ],
                    "season": info["season"],
                    "month": month,
                    "n_forecasts": int(mask.sum()),
                    "GRC_nRMSE": grc_mean_nrmse,
                    "DP_nRMSE": dp_mean_nrmse,
                    "GRC_raw_MSE": float(
                        m["GRC_raw_MSE"]
                    ),
                    "DP_raw_MSE": float(
                        m["DP_raw_MSE"]
                    ),
                    "MSESS_DP": float(
                        m["MSESS_DP"]
                    ),
                }
            )

    results = (
        pd.DataFrame(rows)
        .sort_values(
            ["region", "month"]
        )
        .reset_index(drop=True)
    )

    DATA_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        SKILL_CSV_PATH,
        index=False,
    )

    return results


# =============================================================================
# Part 6: Merge ACF and skill
# =============================================================================

def build_plot_dataframe(
    acf_df,
    skill_df,
):
    acf_rows = []

    for region in REGIONS:
        region_acf = acf_df.loc[
            (acf_df["region"] == region)
            & acf_df["week"].between(
                1,
                N_LAGS,
            )
        ]

        for month, info in SEASONS.items():
            mean_acf = float(
                region_acf[
                    info["acf_column"]
                ].mean()
            )

            acf_rows.append(
                {
                    "region": region,
                    "forecast_start": (
                        info["forecast_start"]
                    ),
                    "mean_seasonal_acf": mean_acf,
                }
            )

    seasonal_acf = pd.DataFrame(
        acf_rows
    )

    plot_df = skill_df.merge(
        seasonal_acf,
        on=[
            "region",
            "forecast_start",
        ],
        how="inner",
        validate="one_to_one",
    )

    return plot_df


# =============================================================================
# Part 7: Correlations / figure
# =============================================================================

def correlation_summary(x, y):
    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    pearson_r, pearson_p = pearsonr(
        x,
        y,
    )

    spearman_r, spearman_p = spearmanr(
        x,
        y,
    )

    return {
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
    }


def format_p(p):
    if p < 0.001:
        return "<0.001"

    return f"={p:.3f}"


def create_figure(plot_df, fig_path, fig_dpi):
    region_colors = load_region_colors()

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.4, 13.2),
        sharex=True,
    )

    panel_specs = [
        {
            "column": "GRC_nRMSE",
            "ylabel": "GRC nRMSE",
            "letter": "a",
        },
        {
            "column": "DP_nRMSE",
            "ylabel": "DP nRMSE",
            "letter": "b",
        },
        {
            "column": "MSESS_DP",
            "ylabel": r"$\mathrm{MSESS}_{\mathrm{DP}}$",
            "letter": "c",
        },
    ]

    marker_by_start = {
        info["forecast_start"]: info["marker"]
        for info in SEASONS.values()
    }

    for ax, spec in zip(axes, panel_specs):
        y_col = spec["column"]

        for _, row in plot_df.iterrows():
            ax.scatter(
                row["mean_seasonal_acf"],
                row[y_col],
                color=region_colors[row["region"]],
                marker=marker_by_start[row["forecast_start"]],
                s=110,
                edgecolor="black",
                linewidth=0.7,
                zorder=3,
            )

        stats = correlation_summary(
            plot_df["mean_seasonal_acf"],
            plot_df[y_col],
        )

        stats_text = (
            f"Pearson $r$ = {stats['pearson_r']:.2f}, $p${format_p(stats['pearson_p'])}\n"
            f"Spearman $\\rho$ = {stats['spearman_r']:.2f}, $p${format_p(stats['spearman_p'])}"
        )

        ax.text(
            0.03,
            0.96,
            stats_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11.5,
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "0.6",
                "boxstyle": "round,pad=0.3",
            },
        )

        x = plot_df["mean_seasonal_acf"].to_numpy(dtype=float)
        y = plot_df[y_col].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)

        if valid.sum() >= 2 and stats["pearson_p"] < 0.10:
            slope, intercept = np.polyfit(x[valid], y[valid], 1)
            x_line = np.linspace(x[valid].min(), x[valid].max(), 100)
            ax.plot(
                x_line,
                slope * x_line + intercept,
                color="0.35",
                linestyle="--",
                linewidth=1.7,
                zorder=1,
            )

        ax.text(
            0.01, 1.02, spec["letter"],
            transform=ax.transAxes,
            ha="left", va="bottom",
            fontsize=18, fontweight="bold",
        )

        ax.set_xlabel(
            r"Mean SPEI$_3$ ACF",
            fontsize=15,
            fontweight="bold",
            labelpad=8,
        )

        ax.set_ylabel(
            spec["ylabel"],
            fontsize=15,
            fontweight="bold",
            labelpad=8,
        )

        ax.tick_params(axis="both", labelsize=12)
        ax.grid(alpha=0.25, zorder=0)

    axes[2].axhline(0, color="0.4", linestyle=":", linewidth=1.2, zorder=0)

    # Two boxed legends inside panel c, bottom right
    region_handles = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=region_colors[region], markeredgecolor="black",
               markersize=8.5, label=REGION_SHORT_LABELS[region])
        for region in REGIONS
    ]

    season_handles = [
        Line2D([0], [0], marker=info["marker"], linestyle="None", color="black",
               markerfacecolor="white", markeredgecolor="black",
               markersize=8.5, label=info["forecast_start"])
        for info in SEASONS.values()
    ]

    leg1 = axes[2].legend(
        handles=region_handles,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.28),
        ncol=1,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.5",
        fontsize=10.5,
        title="Region",
        title_fontsize=11.5,
        borderpad=0.6,
        labelspacing=0.35,
        handletextpad=0.5,
    )
    axes[2].add_artist(leg1)

    axes[2].legend(
        handles=season_handles,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.5",
        fontsize=10.5,
        title="Start",
        title_fontsize=11.5,
        borderpad=0.6,
        labelspacing=0.35,
        columnspacing=0.8,
        handletextpad=0.5,
    )

    fig.tight_layout(rect=[0.06, 0.03, 0.98, 0.99], h_pad=2.0)
    fig.savefig(fig_path, dpi=fig_dpi, bbox_inches="tight")
    plt.close(fig)

def print_correlation_summary(
    plot_df,
):
    metrics = [
        ("GRC_nRMSE", "GRC nRMSE"),
        ("DP_nRMSE", "DP nRMSE"),
        ("MSESS_DP", "MSESS relative to DP"),
    ]

    print("\nCorrelation summary")
    print("=" * 72)

    for column, label in metrics:
        stats = correlation_summary(
            plot_df[
                "mean_seasonal_acf"
            ],
            plot_df[column],
        )

        print(f"\n{label}")
        print(
            f"  Pearson:  r = "
            f"{stats['pearson_r']:.4f}, "
            f"p = {stats['pearson_p']:.6f}"
        )
        print(
            f"  Spearman: rho = "
            f"{stats['spearman_r']:.4f}, "
            f"p = {stats['spearman_p']:.6f}"
        )


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Create Figure 10 seasonal ACF vs forecast performance."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PAPER_OUTPUT_DIR,
        help="Directory where the final figure PNG will be saved.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=FIG_DPI,
        help="Output DPI for the PNG.",
    )
    args = parser.parse_args()

    DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig_path = args.output_dir / FIG_FILENAME

    print("=" * 88)
    print("1. Reading seasonal SPEI3 ACFs")
    print("=" * 88)

    acf_df = calculate_seasonal_acfs()

    print("\n" + "=" * 88)
    print("2. Reading saved nRMSE and Murphy MSE values")
    print("=" * 88)

    skill_df = calculate_seasonal_skill()

    print("\n" + "=" * 88)
    print("3. Creating figure")
    print("=" * 88)

    plot_df = build_plot_dataframe(acf_df, skill_df)
    create_figure(plot_df, fig_path, args.dpi)

    print_correlation_summary(plot_df)

    print("\nFinished")
    print(f"Skill CSV: {SKILL_CSV_PATH}")
    print(f"Figure:    {fig_path}")


if __name__ == "__main__":
    main()

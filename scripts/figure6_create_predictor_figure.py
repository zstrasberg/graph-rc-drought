#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import FINAL_GRC_FORECAST_ROOT, PAPER_FIGURES_ROOT



# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
DEFAULT_FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT

DEFAULT_OUTPUT_DIR = Path(os.environ.get("FIGURE_OUTPUT_DIR", str(PAPER_FIGURES_ROOT)))
DEFAULT_DPI = int(os.environ.get("FIGURE_DPI", "400"))


# ---------------------------------------------------------------------
# Plot settings
# ---------------------------------------------------------------------
variables = [
    "PREC_ACC_NC",
    "SMOIS_TOP_1M",
    "VPD",
    "PET",
]

# Compact manuscript titles.
variable_titles = {
    "PREC_ACC_NC": r"$P$",
    "SMOIS_TOP_1M": r"$\theta_{1\,\mathrm{m}}$",
    "VPD": "VPD",
    "PET": "PET",
}

region_order = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

region_labels = {
    "san_joaquin": "SJ",
    "rio_grande_elephant_butte": "RGEB",
    "puget_sound": "PS",
    "white_yampa": "WY",
    "smoky_hill": "SH",
}

region_colors = {
    "san_joaquin": "tab:blue",
    "rio_grande_elephant_butte": "tab:orange",
    "puget_sound": "tab:green",
    "white_yampa": "tab:red",
    "smoky_hill": "tab:purple",
}

MAX_FORECAST_WEEKS = 13


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def load_postprocessed_nrmse(
    forecast_root: Path,
    variables: list[str],
    max_forecast_weeks: int = 13,
) -> pd.DataFrame:
    """
    Load regional ensemble-mean predictor nRMSE values produced by
    scripts/calculate_ensemble_errors.py.

    The postprocessing CSV stores ensemble_mean_rmse calculated from the
    normalized ensemble-mean forecast and normalized ground truth. On that
    standardized forecast scale, ensemble_mean_rmse is the nRMSE plotted here.
    """
    input_csv = (
        forecast_root
        / "errors"
        / "all_regions_all_variables_skill_by_rollout_week.csv"
    )

    if not input_csv.exists():
        raise FileNotFoundError(
            "Missing postprocessed predictor-error summary:\n"
            f"{input_csv}\n"
            "Run scripts/calculate_ensemble_errors.py first."
        )

    df = pd.read_csv(input_csv)

    required_columns = {
        "region",
        "variable",
        "rollout_week",
        "ensemble_mean_rmse",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns from {input_csv}: "
            f"{sorted(missing_columns)}"
        )

    df = df.loc[
        df["variable"].isin(variables)
        & df["region"].isin(region_order)
        & df["rollout_week"].between(1, max_forecast_weeks)
    ].copy()

    if df.empty:
        raise RuntimeError(
            "No Figure 6 predictor-error rows remained after filtering "
            f"{input_csv}."
        )

    # One regional value per variable/week. This should already be unique in
    # the postprocessing output; groupby makes the plotting input robust to
    # accidental duplicate rows without changing the intended weighting.
    regional_nrmse = (
        df.groupby(
            ["variable", "region", "rollout_week"],
            as_index=False,
        )["ensemble_mean_rmse"]
        .mean()
        .rename(
            columns={
                "rollout_week": "forecast_week",
                "ensemble_mean_rmse": "nrmse",
            }
        )
    )

    expected_regions = set(region_order)
    for variable in variables:
        present_regions = set(
            regional_nrmse.loc[
                regional_nrmse["variable"] == variable,
                "region",
            ]
        )
        missing_regions = expected_regions - present_regions
        if missing_regions:
            raise RuntimeError(
                f"{variable}: missing postprocessed Figure 6 data for regions: "
                f"{sorted(missing_regions)}"
            )

    return regional_nrmse


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.08,
        1.03,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=19,
        fontweight="bold",
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Create final-paper Figure 6.")
    parser.add_argument(
        "--forecast-root",
        type=Path,
        default=DEFAULT_FORECAST_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
    )
    args = parser.parse_args()

    regional_nrmse = load_postprocessed_nrmse(
        forecast_root=args.forecast_root,
        variables=variables,
        max_forecast_weeks=MAX_FORECAST_WEEKS,
    )

    # Give each region equal weight in the overall mean.
    mean_nrmse = (
        regional_nrmse
        .groupby(["variable", "forecast_week"], as_index=False)["nrmse"]
        .mean()
    )

    # -----------------------------------------------------------------
    # Create paper figure
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(14, 9.5),
        sharex=True,
        sharey=True,
    )
    axes = axes.ravel()

    for panel_index, (ax, variable) in enumerate(zip(axes, variables)):
        variable_df = regional_nrmse.loc[
            regional_nrmse["variable"] == variable
        ]

        for region in region_order:
            region_df = (
                variable_df.loc[variable_df["region"] == region]
                .sort_values("forecast_week")
            )
            if region_df.empty:
                continue

            ax.plot(
                region_df["forecast_week"],
                region_df["nrmse"],
                color=region_colors[region],
                linestyle="--",
                linewidth=2.0,
                marker="o",
                markersize=4.8,
                alpha=0.85,
                label=region_labels[region],
            )

        variable_mean = (
            mean_nrmse.loc[mean_nrmse["variable"] == variable]
            .sort_values("forecast_week")
        )
        ax.plot(
            variable_mean["forecast_week"],
            variable_mean["nrmse"],
            color="black",
            linestyle="-",
            linewidth=3.2,
            marker="o",
            markersize=5.2,
            label="Mean",
            zorder=10,
        )

        # Panel lettering consistent with the other final figures.
        add_panel_label(ax, chr(97 + panel_index))

        # Large abbreviation-only subfigure titles.
        ax.set_title(
            variable_titles.get(variable, variable),
            fontsize=20,
            fontweight="bold",
            pad=8,
        )

        # Common comparison range and reference line.
        ax.set_ylim(0.0, 1.1)
        ax.axhline(
            1.0,
            color="0.35",
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            zorder=0,
        )

        available_weeks = sorted(variable_df["forecast_week"].unique())
        ax.set_xticks(available_weeks)
        ax.grid(True, alpha=0.22)
        ax.tick_params(axis="both", labelsize=12)

    # Simplified shared-style axis labeling.
    for ax in (axes[0], axes[2]):
        ax.set_ylabel(
            "Mean nRMSE",
            fontsize=15,
            fontweight="bold",
            labelpad=7,
        )

    for ax in axes[2:]:
        ax.set_xlabel(
            "Forecast week",
            fontsize=15,
            fontweight="bold",
            labelpad=7,
        )

    # Boxed legend in bottom-right of PET panel.
    handles, labels = axes[0].get_legend_handles_labels()
    axes[3].legend(
        handles,
        labels,
        loc="lower right",
        fontsize=11,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.55",
        facecolor="white",
        ncol=1,
        borderpad=0.7,
    )

    # No overall title.
    fig.tight_layout(pad=1.4, w_pad=2.4, h_pad=2.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "figure6_predictor_nrmse_by_forecast_week.png"
    fig.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figure: {output_path}")


if __name__ == "__main__":
    main()

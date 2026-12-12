#!/usr/bin/env python3
"""
Create raw-persistence vs damped-persistence nRMSE figure.

Reads the existing generic-all-seasons persistence baseline summaries from:

    results/persistence_baselines/{raw|damped}/
        <region>/SPEI3/generic_all_seasons_average/

No baseline forecasts are recomputed.

Figure layout:
    - 5 regional panels
    - 1 overall panel (equal-weight mean across regions)

Metric:
    mean nRMSE by forecast lead week
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import FIGURES_ROOT, PAPER_FIGURES_ROOT, REFERENCE_RESULTS_ROOT, RESULTS_ROOT



# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
_CURRENT_BASELINE_ROOT = RESULTS_ROOT / "persistence_baselines"
_REFERENCE_BASELINE_ROOT = REFERENCE_RESULTS_ROOT / "persistence_baselines"
BASELINE_ROOT = (
    _CURRENT_BASELINE_ROOT
    if all((_CURRENT_BASELINE_ROOT / kind).exists() for kind in ("raw", "damped"))
    else _REFERENCE_BASELINE_ROOT
)

OUTPUT_ROOT = FIGURES_ROOT / "diagnostics" / "persistence_baselines"

PAPER_OUTPUT_DIR = PAPER_FIGURES_ROOT
DATA_OUTPUT_DIR = OUTPUT_ROOT / "data"


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
VARIABLE = "SPEI3"

REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "smoky_hill",
    "puget_sound",
    "white_yampa",
]

REGION_TITLES = {
    "san_joaquin": "San Joaquin",
    "rio_grande_elephant_butte": "Rio Grande–Elephant Butte",
    "smoky_hill": "Smoky Hill",
    "puget_sound": "Puget Sound",
    "white_yampa": "White–Yampa",
}

BASELINE_LABELS = {
    "raw": "Raw persistence",
    "damped": "Damped persistence",
}

N_LAGS = 13


# ---------------------------------------------------------------------
# Read existing nRMSE summaries
# ---------------------------------------------------------------------
def find_nrmse_summary_csv(
    baseline_type,
    region,
    variable=VARIABLE,
):
    """
    Find the generic-all-seasons mean-nRMSE summary CSV.

    The persistence scripts have used slightly different filenames over
    development, so search the expected directory rather than hard-coding
    one exact basename.
    """
    base_dir = (
        BASELINE_ROOT
        / baseline_type
        / region
        / variable
        / "generic_all_seasons_average"
    )

    if not base_dir.exists():
        raise FileNotFoundError(
            f"Baseline directory not found:\n{base_dir}"
        )

    candidates = sorted(
        base_dir.glob("*mean_nrmse_by_lag.csv")
    )

    if not candidates:
        candidates = sorted(
            base_dir.glob("*nrmse*.csv")
        )

    if not candidates:
        raise FileNotFoundError(
            f"Could not find an nRMSE summary CSV in:\n{base_dir}"
        )

    # Prefer the generic-all-seasons summary when multiple candidates exist.
    preferred = [
        p for p in candidates
        if "generic_all_seasons" in p.name
    ]

    if preferred:
        return preferred[0]

    return candidates[0]


def read_mean_nrmse_curve(
    baseline_type,
    region,
    variable=VARIABLE,
):
    path = find_nrmse_summary_csv(
        baseline_type=baseline_type,
        region=region,
        variable=variable,
    )

    print(
        f"{baseline_type:>6} | {region:<28} | {path}"
    )

    df = pd.read_csv(path)

    # -----------------------------------------------------------------
    # Format 1: long table with columns like
    #   season, lag, mean_nrmse
    # -----------------------------------------------------------------
    if "lag" in df.columns:
        metric_candidates = [
            "mean_nrmse",
            "nrmse",
            "mean_nRMSE",
            "nRMSE",
        ]

        metric_col = next(
            (
                col for col in metric_candidates
                if col in df.columns
            ),
            None,
        )

        if metric_col is None:
            raise ValueError(
                f"Could not find an nRMSE column in:\n{path}\n"
                f"Columns: {list(df.columns)}"
            )

        if "season" in df.columns:
            all_season_labels = [
                "all_seasons_mean",
                "all_seasons_average",
                "all_seasons",
            ]

            subset = df[
                df["season"].astype(str).isin(
                    all_season_labels
                )
            ].copy()

            if not subset.empty:
                df = subset

        df = (
            df.loc[
                df["lag"].between(1, N_LAGS)
            ]
            .sort_values("lag")
            .copy()
        )

        if df.empty:
            raise ValueError(
                f"No lead weeks 1-{N_LAGS} found in:\n{path}"
            )

        out = df[["lag", metric_col]].rename(
            columns={metric_col: "mean_nrmse"}
        )

    # -----------------------------------------------------------------
    # Format 2: wide table with one row per season and lead weeks
    # stored in columns "1" ... "13", e.g.
    #   season, 1, 2, 3, ..., 13
    # -----------------------------------------------------------------
    else:
        lead_cols = [
            str(i)
            for i in range(1, N_LAGS + 1)
            if str(i) in df.columns
        ]

        if len(lead_cols) != N_LAGS:
            raise ValueError(
                f"Could not identify lead-week nRMSE columns in:\n{path}\n"
                f"Expected columns 1-{N_LAGS}; found: {lead_cols}\n"
                f"All columns: {list(df.columns)}"
            )

        if "season" not in df.columns:
            raise ValueError(
                f"Wide-format nRMSE table has no 'season' column:\n{path}"
            )

        all_season_labels = [
            "all_seasons_mean",
            "all_seasons_average",
            "all_seasons",
        ]

        subset = df[
            df["season"].astype(str).isin(
                all_season_labels
            )
        ].copy()

        if subset.empty:
            # If no explicit all-season row exists, average the seasonal
            # rows equally. This matches the intended generic-all-seasons
            # comparison.
            mean_values = df[lead_cols].astype(float).mean(axis=0)
        else:
            mean_values = subset.iloc[0][lead_cols].astype(float)

        out = pd.DataFrame(
            {
                "lag": np.arange(1, N_LAGS + 1),
                "mean_nrmse": mean_values.to_numpy(dtype=float),
            }
        )

    out["baseline"] = baseline_type
    out["region"] = region

    return out


# ---------------------------------------------------------------------
# Assemble all regions
# ---------------------------------------------------------------------
all_curves = []

for region in REGIONS:
    for baseline_type in ["raw", "damped"]:
        all_curves.append(
            read_mean_nrmse_curve(
                baseline_type=baseline_type,
                region=region,
            )
        )

curves = pd.concat(
    all_curves,
    ignore_index=True,
)

# Equal-weight mean across the five regions.
overall = (
    curves
    .groupby(
        ["baseline", "lag"],
        as_index=False,
    )["mean_nrmse"]
    .mean()
)

overall["region"] = "overall"

plot_df = pd.concat(
    [curves, overall],
    ignore_index=True,
)


# ---------------------------------------------------------------------
# Save plotted data
# ---------------------------------------------------------------------
DATA_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

data_path = (
    DATA_OUTPUT_DIR
    / "raw_vs_damped_persistence_mean_nrmse_by_lag.csv"
)

plot_df.to_csv(
    data_path,
    index=False,
)


# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------
fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 9),
    sharex=True,
    sharey=True,
)

axes = axes.ravel()

panel_regions = REGIONS + ["overall"]

for panel_index, (ax, region) in enumerate(
    zip(axes, panel_regions)
):
    region_df = plot_df[
        plot_df["region"] == region
    ]

    raw_df = (
        region_df[
            region_df["baseline"] == "raw"
        ]
        .sort_values("lag")
    )

    damped_df = (
        region_df[
            region_df["baseline"] == "damped"
        ]
        .sort_values("lag")
    )

    ax.plot(
        raw_df["lag"],
        raw_df["mean_nrmse"],
        marker="o",
        linewidth=2.0,
        label=BASELINE_LABELS["raw"],
    )

    ax.plot(
        damped_df["lag"],
        damped_df["mean_nrmse"],
        marker="o",
        linewidth=2.0,
        linestyle="--",
        label=BASELINE_LABELS["damped"],
    )

    # Climatology reference: nRMSE = 1
    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2,
        color="black",
        alpha=0.7,
        label="Climatology (nRMSE = 1)" if panel_index == 0 else None,
        zorder=0,
    )

    if region == "overall":
        title = "Overall"
    else:
        title = REGION_TITLES[region]

    ax.set_title(
        f"({chr(97 + panel_index)}) {title}",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xticks(
        np.arange(1, N_LAGS + 1)
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.set_xlabel(
        "Forecast week",
        fontsize=11,
    )

    ax.set_ylabel(
        "Mean nRMSE",
        fontsize=11,
    )


# Shared legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.985),
    ncol=2,
    frameon=False,
    fontsize=11,
)

fig.suptitle(
    r"SPEI$_3$ Raw vs. Damped Persistence",
    fontsize=16,
    fontweight="bold",
    y=1.015,
)

fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)


# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------
PAPER_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

figure_path = (
    PAPER_OUTPUT_DIR
    / "appendix_figure1_raw_vs_damped_persistence_mean_nrmse.png"
)

fig.savefig(
    figure_path,
    dpi=400,
    bbox_inches="tight",
)

plt.close(fig)

print()
print(f"Saved figure: {figure_path}")
print(f"Saved data:   {data_path}")

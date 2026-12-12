#!/usr/bin/env python3
"""
Create paper-ready Murphy decomposition figure (Figure 11).

This version:
- makes the figure vertical (3 x 1)
- removes the overall title
- keeps panel titles
- uses larger/bolder text to match the paper style guide
- places the legend in the bottom-left of the bottom panel
- saves only a PNG named figure11_murphy_decomposition_summary.png

Reads:
    results/murphy_decomposition/murphy_pooled_by_lead.csv

Saves:
    <output-dir>/figure11_murphy_decomposition_summary.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import PAPER_FIGURES_ROOT, RESULTS_ROOT



# ---------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------
DEFAULT_INPUT_CSV = (
    RESULTS_ROOT / "murphy_decomposition" / "murphy_pooled_by_lead.csv"
)
DEFAULT_OUTPUT_DIR = PAPER_FIGURES_ROOT
DEFAULT_OUTPUT_NAME = "figure11_murphy_decomposition_summary.png"


MODEL_ORDER = ["ensemble_mean", "damped_persistence"]
MODEL_LABELS = {
    "ensemble_mean": "GRC",
    "damped_persistence": "DP",
}
MODEL_COLORS = {
    "ensemble_mean": "tab:blue",
    "damped_persistence": "0.25",
}
MODEL_LINESTYLES = {
    "ensemble_mean": "-",
    "damped_persistence": "--",
}

PANEL_SPECS = [
    {
        "column": "r_squared",
        "title": r"Correlation contribution ($r^2$)",
        "letter": "a",
    },
    {
        "column": "amplitude_penalty",
        "title": "Amplitude penalty",
        "letter": "b",
    },
    {
        "column": "bias_penalty",
        "title": "Bias penalty",
        "letter": "c",
    },
]


# ---------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Figure 11 Murphy decomposition figure.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to murphy_pooled_by_lead.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the PNG will be saved.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=400,
        help="Output PNG DPI.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------
# Load and summarize data
# ---------------------------------------------------------------------
def load_summary(input_csv: Path) -> pd.DataFrame:
    if not input_csv.exists():
        raise FileNotFoundError(f"Murphy decomposition CSV not found:\n{input_csv}")

    df = pd.read_csv(input_csv)

    required = {
        "region",
        "model",
        "lead_week",
        "r_squared",
        "amplitude_penalty",
        "bias_penalty",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns from {input_csv}: {sorted(missing)}"
        )

    df = df.loc[
        df["model"].isin(MODEL_ORDER) & df["lead_week"].between(1, 13)
    ].copy()

    if df.empty:
        raise ValueError(
            "No ensemble_mean / damped_persistence rows found for lead weeks 1-13."
        )

    mean_df = (
        df.groupby(["model", "lead_week"], as_index=False)[
            ["r_squared", "amplitude_penalty", "bias_penalty"]
        ]
        .mean()
    )

    return mean_df


# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------
def style_axis(ax: plt.Axes, show_xlabel: bool) -> None:
    ax.set_xlim(1, 13)
    ax.set_xticks(np.arange(1, 14))
    if show_xlabel:
        ax.set_xlabel("Forecast week", fontsize=15, fontweight="bold", labelpad=6)
    else:
        ax.set_xlabel("")

    ax.set_ylabel("Contribution to MSESS", fontsize=15, fontweight="bold", labelpad=8)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, alpha=0.25)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0, alpha=0.8, zorder=0)


# ---------------------------------------------------------------------
# Main plotting
# ---------------------------------------------------------------------
def create_figure(mean_df: pd.DataFrame, output_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 12.0), sharex=True, sharey=False)

    weeks = np.arange(1, 14)

    for idx, (ax, spec) in enumerate(zip(axes, PANEL_SPECS)):
        col = spec["column"]

        for model in MODEL_ORDER:
            model_df = mean_df.loc[mean_df["model"] == model].sort_values("lead_week")
            ax.plot(
                model_df["lead_week"],
                model_df[col],
                marker="o",
                markersize=5,
                linewidth=2.4,
                linestyle=MODEL_LINESTYLES[model],
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )

        style_axis(ax, show_xlabel=(idx == len(axes) - 1))

        ax.set_title(spec["title"], fontsize=16, fontweight="bold", pad=10)
        ax.text(
            0.01,
            0.98,
            spec["letter"],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=16,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.2),
        )

        if col == "r_squared":
            values = mean_df[col].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                data_min = float(values.min())
                data_max = float(values.max())
                span = data_max - data_min
                if span == 0:
                    span = max(abs(data_max), 0.01)
                pad = 0.10 * span
                lower = min(data_min - pad, 0.0)
                upper = max(data_max + pad, 0.0)
                if lower == 0.0:
                    lower = -0.05 * max(abs(upper), 0.01)
                ax.set_ylim(lower, upper)

    penalty_values = np.concatenate(
        [
            mean_df["amplitude_penalty"].to_numpy(dtype=float),
            mean_df["bias_penalty"].to_numpy(dtype=float),
        ]
    )
    penalty_values = penalty_values[np.isfinite(penalty_values)]

    if len(penalty_values):
        penalty_min = float(penalty_values.min())
        penalty_max = float(penalty_values.max())
        penalty_span = penalty_max - penalty_min
        if penalty_span == 0:
            penalty_span = max(abs(penalty_min), 0.01)
        penalty_pad = 0.10 * penalty_span
        penalty_lower = min(penalty_min - penalty_pad, 0.0)
        penalty_upper = max(penalty_max + penalty_pad, 0.0)
        if penalty_upper == 0.0:
            penalty_upper = 0.05 * max(abs(penalty_lower), 0.01)
        axes[1].set_ylim(penalty_lower, penalty_upper)
        axes[2].set_ylim(penalty_lower, penalty_upper)

    handles, labels = axes[2].get_legend_handles_labels()
    axes[2].legend(
        handles,
        labels,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="0.3",
        framealpha=0.95,
        fontsize=12,
        borderpad=0.7,
        handlelength=2.2,
    )

    fig.tight_layout(rect=[0.07, 0.04, 0.98, 0.99], h_pad=2.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved PNG: {output_path}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    output_path = args.output_dir / DEFAULT_OUTPUT_NAME
    mean_df = load_summary(args.input_csv)
    create_figure(mean_df, output_path, args.dpi)


if __name__ == "__main__":
    main()

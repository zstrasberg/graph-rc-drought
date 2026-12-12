import argparse
import math
import os
from pathlib import Path
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import xarray as xr
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_ROOT, PAPER_FIGURES_ROOT, RESULTS_ROOT



# ============================================================
# Settings
# ============================================================
base_dir = REPO_ROOT

regions = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

region_titles = {
    "san_joaquin": "San Joaquin (SJ)",
    "rio_grande_elephant_butte": "Rio Grande–Elephant Butte (RGEB)",
    "puget_sound": "Puget Sound (PS)",
    "white_yampa": "White–Yampa (WY)",
    "smoky_hill": "Smoky Hill (SH)",
}

panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]

COLOR_CONFIG_PATH = base_dir / "src" / "configs" / "region_colors.yaml"

with open(COLOR_CONFIG_PATH, "r") as f:
    color_cfg = yaml.safe_load(f)

REGION_COLORS = {
    region: color_cfg["regions"][region]["color"]
    for region in regions
}

DEFAULT_OUTPUT_DIR = Path(
    os.environ.get("FIGURE_OUTPUT_DIR", str(PAPER_FIGURES_ROOT))
)
DEFAULT_DPI = int(os.environ.get("FIGURE_DPI", "400"))
OUTPUT_FILENAME = "figure2_regional_climatology_5regions.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create Figure 2 regional climatology figure for the manuscript. "
            "Only a PNG is saved. Output directory and DPI can be controlled "
            "with --output-dir/--dpi or FIGURE_OUTPUT_DIR/FIGURE_DPI."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory in which to save the PNG figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="PNG export resolution in dots per inch.",
    )
    return parser.parse_args()


# ============================================================
# Helpers
# ============================================================
def get_region_dataset_path(region: str) -> Path:
    """Prefer the 8-km processed dataset, with fallback to original filename."""
    candidate_paths = [
        DATA_ROOT / "regions" / region / "processed" / f"{region}_weekly_19791007_20241006_8km.nc",
        DATA_ROOT / "regions" / region / "processed" / f"{region}_weekly_19791007_20241006.nc",
    ]

    for path in candidate_paths:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find a processed weekly file for {region}. Checked:\n"
        + "\n".join(str(p) for p in candidate_paths)
    )


def infer_time_dim(ds):
    if "time" in ds.dims or "time" in ds.coords:
        return "time"

    for name in ds.coords:
        if np.issubdtype(ds[name].dtype, np.datetime64):
            return name

    raise ValueError("Could not infer time dimension/coordinate.")


def spatial_mean(da, time_dim):
    spatial_dims = [d for d in da.dims if d != time_dim]
    if len(spatial_dims) == 0:
        return da
    return da.mean(dim=spatial_dims, skipna=True)


def lighten_color(color, amount=0.45):
    """Blend a color toward white. Larger amount produces a lighter color."""
    rgb = np.array(mcolors.to_rgb(color))
    white = np.array([1.0, 1.0, 1.0])
    out = rgb + amount * (white - rgb)
    return mcolors.to_hex(np.clip(out, 0, 1))


def monthly_climatology_from_weekly(ds):
    time_dim = infer_time_dim(ds)

    if "PREC_ACC_NC" not in ds:
        raise KeyError("PREC_ACC_NC not found in dataset.")
    if "T2" not in ds:
        raise KeyError("T2 not found in dataset.")

    ds = ds.sel({time_dim: ds[time_dim].dt.year.isin(np.arange(1980, 2025))})

    prec = spatial_mean(ds["PREC_ACC_NC"], time_dim)
    t2 = spatial_mean(ds["T2"], time_dim)

    t2_units = str(t2.attrs.get("units", "")).lower()
    if ("k" in t2_units and "deg" not in t2_units) or t2.mean().item() > 100:
        t2 = t2 - 273.15
        t2.attrs["units"] = "°C"
    else:
        t2.attrs["units"] = "°C"

    prec_monthly = prec.resample({time_dim: "MS"}).sum()
    prec_clim = prec_monthly.groupby(f"{time_dim}.month").mean()

    t2_monthly = t2.resample({time_dim: "MS"}).mean()
    t2_clim = t2_monthly.groupby(f"{time_dim}.month").mean()

    months = np.arange(1, 13)

    prec_vals = pd.Series(
        prec_clim.values,
        index=prec_clim["month"].values,
    ).reindex(months).values

    t2_vals = pd.Series(
        t2_clim.values,
        index=t2_clim["month"].values,
    ).reindex(months).values

    annual_prec = prec.resample({time_dim: "YS"}).sum()
    map_mm = float(annual_prec.mean(skipna=True).item())
    mat_c = float(t2.mean(skipna=True).item())

    return months, prec_vals, t2_vals, map_mm, mat_c


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    png_path = args.output_dir / OUTPUT_FILENAME

    clim = {}
    all_prec_max = []
    all_t2_min = []
    all_t2_max = []
    seasonal_summary_rows = []

    for region in regions:
        path = get_region_dataset_path(region)

        with xr.open_dataset(path) as ds:
            months, prec_vals, t2_vals, map_mm, mat_c = monthly_climatology_from_weekly(ds)

        clim[region] = {
            "months": months,
            "prec": prec_vals,
            "t2": t2_vals,
            "map_mm": map_mm,
            "mat_c": mat_c,
        }

        all_prec_max.append(np.nanmax(prec_vals))
        all_t2_min.append(np.nanmin(t2_vals))
        all_t2_max.append(np.nanmax(t2_vals))

        three_month_periods = {
            "JFM": (1, 2, 3),
            "AMJ": (4, 5, 6),
            "JAS": (7, 8, 9),
            "OND": (10, 11, 12),
        }
        three_month_precip = {
            label: float(np.nansum(prec_vals[np.array(month_nums) - 1]))
            for label, month_nums in three_month_periods.items()
        }
        driest_period = min(three_month_precip, key=three_month_precip.get)
        rainiest_period = max(three_month_precip, key=three_month_precip.get)
        seasonal_summary_rows.append({
            "region": region,
            "region_title": region_titles[region],
            "JFM_mm": three_month_precip["JFM"],
            "AMJ_mm": three_month_precip["AMJ"],
            "JAS_mm": three_month_precip["JAS"],
            "OND_mm": three_month_precip["OND"],
            "driest_3_month_period": driest_period,
            "driest_3_month_precip_mm": three_month_precip[driest_period],
            "rainiest_3_month_period": rainiest_period,
            "rainiest_3_month_precip_mm": three_month_precip[rainiest_period],
        })

    climatology_results_dir = RESULTS_ROOT / "climatology"
    climatology_results_dir.mkdir(parents=True, exist_ok=True)
    selection_csv = climatology_results_dir / "regional_driest_rainiest_3month_periods.csv"
    pd.DataFrame(seasonal_summary_rows).to_csv(selection_csv, index=False)
    print(f"Saved seasonal selection data: {selection_csv}")

    # Unified precipitation and temperature scales across all panels.
    prec_ymax = math.ceil((max(all_prec_max) * 1.10) / 25.0) * 25.0
    t2_ymin = math.floor(min(all_t2_min) - 1)
    t2_ymax = math.ceil(max(all_t2_max) + 1)

    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(15, 12.5),
        constrained_layout=False,
    )
    axes = axes.flatten()

    for i, region in enumerate(regions):
        ax = axes[i]
        ax2 = ax.twinx()

        months = clim[region]["months"]
        prec_vals = clim[region]["prec"]
        t2_vals = clim[region]["t2"]

        line_color = REGION_COLORS[region]
        bar_color = lighten_color(line_color, amount=0.58)

        ax.bar(
            months,
            prec_vals,
            color=bar_color,
            edgecolor="black",
            linewidth=0.8,
            alpha=0.95,
            width=0.76,
            zorder=2,
        )

        temp_line, = ax2.plot(
            months,
            t2_vals,
            color=line_color,
            marker="o",
            linewidth=2.8,
            markersize=6.5,
            zorder=4,
        )

        # Thin black outline improves contrast while preserving the region color.
        temp_line.set_path_effects([
            pe.Stroke(linewidth=4.2, foreground="black"),
            pe.Normal(),
        ])

        # Compact panel header: region title followed by MAP/MAT summary.
        ax.set_title(
            region_titles[region],
            fontsize=19,
            fontweight="bold",
            pad=25,
        )

        ax.text(
            0.5,
            1.015,
            f"MAP: {clim[region]['map_mm']:.0f} mm yr$^{{-1}}$  ·  "
            f"MAT: {clim[region]['mat_c']:.1f} °C",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=14,
        )

        # Explicit manuscript panel label.
        ax.text(
            0.015,
            0.97,
            panel_labels[i],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=17,
            fontweight="bold",
            zorder=6,
        )

        ax.set_xticks(months)
        ax.set_xticklabels(month_labels, rotation=0, fontsize=12.5)
        ax.set_xlim(0.4, 12.6)

        ax.set_ylim(0, prec_ymax)
        ax2.set_ylim(t2_ymin, t2_ymax)

        ax.tick_params(axis="y", labelsize=13)
        ax2.tick_params(axis="y", labelsize=13)

        # Shared-looking axes: precipitation ticks on left-column panels,
        # temperature ticks on right-column panels.
        if i % 2 == 0:
            ax.tick_params(axis="y", labelleft=True)
        else:
            ax.tick_params(axis="y", labelleft=False)

        if i % 2 == 1:
            ax2.tick_params(axis="y", labelright=True)
        else:
            ax2.tick_params(axis="y", labelright=False)

        ax.grid(axis="y", alpha=0.28, linewidth=0.8, zorder=1)

    # Leave the sixth panel blank.
    axes[-1].axis("off")

    # Unified figure-level axis labels; no overall figure title.
    fig.text(
        0.015,
        0.52,
        "Mean monthly precipitation (mm)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.985,
        0.52,
        "Mean monthly temperature (°C)",
        rotation=-90,
        va="center",
        ha="center",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.025,
        "Month",
        va="center",
        ha="center",
        fontsize=17,
        fontweight="bold",
    )

    # Manual spacing leaves room for shared axis labels while keeping panels large.
    fig.subplots_adjust(
        left=0.075,
        right=0.925,
        bottom=0.07,
        top=0.965,
        hspace=0.34,
        wspace=0.12,
    )

    fig.savefig(
        png_path,
        dpi=args.dpi,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)

    print(f"Saved Figure 2 PNG to: {png_path}")
    print(f"DPI: {args.dpi}")


if __name__ == "__main__":
    main()

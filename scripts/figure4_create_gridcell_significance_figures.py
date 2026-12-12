#!/usr/bin/env python3
"""Create Figure 4 from precomputed paired GRC/DP grid-cell errors.

Responsibilities of this script are intentionally limited to:

1. load paired grid-cell squared errors created by
   ``calculate_gridcell_paired_errors.py``;
2. perform paired two-sided t-tests across forecast starts for each grid cell
   and lead week;
3. apply Benjamini-Hochberg FDR correction separately within each
   region × forecast-week map (q = 0.05 by default);
4. count the number of weeks (1–13) in which GRC significantly outperforms DP;
5. plot the final paper figure for Puget Sound and Smoky Hill.

Why raw squared error is valid here
-----------------------------------
At a fixed grid cell, nMSE is squared error divided by one fixed positive
normalization variance. Multiplying every paired difference by that same
positive constant does not change the paired t statistic or p-value. Therefore
paired tests on DP_SE - GRC_SE are algebraically identical to paired tests on
DP_nMSE - GRC_nMSE at that grid cell.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from scipy.stats import t as student_t
import xarray as xr


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_ROOT, PAPER_FIGURES_ROOT, RESULTS_ROOT
DEFAULT_STATS_DIR = RESULTS_ROOT / "gridcell_significance"
DEFAULT_OUTPUT_DIR = PAPER_FIGURES_ROOT
HUC6_MASK_DIR = DATA_ROOT / "huc6_nc_files"

HUC6_MASK_FILES = {
    "puget_sound": "huc6_171100_puget-sound_conus404_mask.nc",
    "smoky_hill": "huc6_102600_smoky-hill_conus404_mask.nc",
}

REGIONS = ["puget_sound", "smoky_hill"]
REGION_LABELS = {
    "puget_sound": "Puget Sound (PS)",
    "smoky_hill": "Smoky Hill (SH)",
}

VARIABLE = "SPEI3"
N_LAGS = 13
FDR_Q = 0.05


def open_nc(path: Path) -> xr.Dataset:
    return xr.open_dataset(path, engine="h5netcdf", cache=False)


def benjamini_hochberg(p_values: np.ndarray, q: float = 0.05):
    """Return BH-adjusted p-values and rejection flags for an arbitrary array."""
    p = np.asarray(p_values, dtype=float)
    flat = p.ravel()
    valid = np.isfinite(flat)
    pv = flat[valid]

    q_flat = np.full(flat.shape, np.nan, dtype=float)
    reject_flat = np.zeros(flat.shape, dtype=bool)

    m = len(pv)
    if m == 0:
        return q_flat.reshape(p.shape), reject_flat.reshape(p.shape)

    order = np.argsort(pv)
    ranked = pv[order]
    thresholds = q * np.arange(1, m + 1) / m
    passing = ranked <= thresholds

    if np.any(passing):
        cutoff = ranked[np.max(np.where(passing)[0])]
        reject_valid = pv <= cutoff
    else:
        reject_valid = np.zeros(m, dtype=bool)

    adj_ranked = ranked * m / np.arange(1, m + 1)
    adj_ranked = np.minimum.accumulate(adj_ranked[::-1])[::-1]
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)

    adj_valid = np.empty(m, dtype=float)
    adj_valid[order] = adj_ranked

    q_flat[valid] = adj_valid
    reject_flat[valid] = reject_valid
    return q_flat.reshape(p.shape), reject_flat.reshape(p.shape)


def paired_gridcell_test(
    grc_se: np.ndarray,
    dp_se: np.ndarray,
    fdr_q: float,
) -> dict[str, np.ndarray]:
    """Paired two-sided t-test across forecast starts for one lead week."""
    if grc_se.shape != dp_se.shape:
        raise ValueError(f"GRC/DP shape mismatch: {grc_se.shape} vs {dp_se.shape}")

    diff = dp_se - grc_se
    valid = np.isfinite(diff)
    n = valid.sum(axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_diff = np.nanmean(diff, axis=0)
        sd_diff = np.nanstd(diff, axis=0, ddof=1)
        se_diff = sd_diff / np.sqrt(n)

    t_stat = np.full(mean_diff.shape, np.nan, dtype=float)
    p_value = np.full(mean_diff.shape, np.nan, dtype=float)

    regular = (
        (n >= 2)
        & np.isfinite(mean_diff)
        & np.isfinite(se_diff)
        & (se_diff > 0)
    )
    t_stat[regular] = mean_diff[regular] / se_diff[regular]
    p_value[regular] = 2.0 * student_t.sf(
        np.abs(t_stat[regular]), df=n[regular] - 1
    )

    # Deterministic zero-variance paired differences.
    zero_se = (
        (n >= 2)
        & np.isfinite(mean_diff)
        & ((se_diff == 0) | ~np.isfinite(se_diff))
    )
    p_value[zero_se & (mean_diff != 0)] = 0.0
    p_value[zero_se & (mean_diff == 0)] = 1.0

    q_value, reject = benjamini_hochberg(p_value, q=fdr_q)

    return {
        "mean_diff": mean_diff,
        "p_value": p_value,
        "q_value": q_value,
        "better": reject & (mean_diff > 0),
        "worse": reject & (mean_diff < 0),
        "n_pairs": n,
    }


def compute_region_better_week_count(
    paired_path: Path,
    *,
    variable: str,
    n_lags: int,
    fdr_q: float,
) -> xr.Dataset:
    """Calculate BH-significant better weeks from one paired-error NetCDF."""
    ds = open_nc(paired_path)
    try:
        grc_name = f"{variable}_grc_squared_error"
        dp_name = f"{variable}_dp_squared_error"

        for name in (grc_name, dp_name):
            if name not in ds:
                raise KeyError(f"{name!r} missing from {paired_path}")

        grc = ds[grc_name].transpose("forecast_start_date", "lag", "y", "x")
        dp = ds[dp_name].transpose("forecast_start_date", "lag", "y", "x")

        # Producer writes lag coordinates 1..13. Use positional slicing so the
        # convention is unambiguous even if a future file changes coordinates.
        grc = grc.isel(lag=slice(0, n_lags))
        dp = dp.isel(lag=slice(0, n_lags))

        better_by_lag = np.zeros(
            (grc.sizes["lag"], grc.sizes["y"], grc.sizes["x"]),
            dtype=bool,
        )
        mean_diff_by_lag = np.full_like(better_by_lag, np.nan, dtype=float)
        q_value_by_lag = np.full_like(better_by_lag, np.nan, dtype=float)
        n_pairs_by_lag = np.zeros_like(better_by_lag, dtype=np.int16)

        for k in range(grc.sizes["lag"]):
            result = paired_gridcell_test(
                grc.isel(lag=k).values,
                dp.isel(lag=k).values,
                fdr_q=fdr_q,
            )
            better_by_lag[k] = result["better"]
            mean_diff_by_lag[k] = result["mean_diff"]
            q_value_by_lag[k] = result["q_value"]
            n_pairs_by_lag[k] = result["n_pairs"].astype(np.int16)

        better_week_count = better_by_lag.sum(axis=0).astype(np.int16)

        coords: dict = {
            "lag": np.arange(1, grc.sizes["lag"] + 1, dtype=np.int64),
            "y": ds["y"],
            "x": ds["x"],
        }
        for name in ("lat", "lon", "latitude", "longitude"):
            if name in ds.coords:
                coords[name] = ds[name]
            elif name in ds:
                coords[name] = ds[name]

        out = xr.Dataset(
            {
                "significantly_better_by_lag": (
                    ("lag", "y", "x"), better_by_lag.astype(np.int8)
                ),
                "better_week_count": (("y", "x"), better_week_count),
                "mean_dp_minus_grc_squared_error": (
                    ("lag", "y", "x"), mean_diff_by_lag
                ),
                "bh_q_value": (("lag", "y", "x"), q_value_by_lag),
                "n_pairs": (("lag", "y", "x"), n_pairs_by_lag),
            },
            coords=coords,
        )
        out.attrs["test"] = (
            "Paired two-sided t-test on grid-cell squared-error differences "
            "(DP - GRC) across forecast starts."
        )
        out.attrs["multiple_testing"] = (
            f"Benjamini-Hochberg FDR q={fdr_q} separately within each "
            "region x forecast-week map."
        )
        out.attrs["normalization_note"] = (
            "At each cell, fixed positive variance normalization leaves the paired "
            "t statistic and p-value unchanged; squared-error and nMSE tests are equivalent."
        )
        return out
    finally:
        ds.close()


def draw_huc6_outline(
    ax,
    region: str,
    reference_ds: xr.Dataset,
    linewidth: float = 1.4,
) -> None:
    mask_path = HUC6_MASK_DIR / HUC6_MASK_FILES[region]
    if not mask_path.exists():
        raise FileNotFoundError(f"HUC6 mask not found: {mask_path}")

    mask_ds = open_nc(mask_path)
    try:
        mask = mask_ds["huc6_mask"]
        x = reference_ds["x"].values
        y = reference_ds["y"].values
        dx = float(np.nanmedian(np.diff(mask_ds["x"].values)))
        dy = float(np.nanmedian(np.diff(mask_ds["y"].values)))

        x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
        y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
        x_slice = slice(x_min - abs(dx), x_max + abs(dx))

        if mask_ds["y"].values[0] <= mask_ds["y"].values[-1]:
            y_slice = slice(y_min - abs(dy), y_max + abs(dy))
        else:
            y_slice = slice(y_max + abs(dy), y_min - abs(dy))

        mask = mask.sel(x=x_slice, y=y_slice)
        ax.contour(
            mask["x"].values,
            mask["y"].values,
            mask.values,
            levels=[0.5],
            colors="black",
            linewidths=linewidth,
            zorder=10,
        )
    finally:
        mask_ds.close()


def set_panel_limits(ax, ds: xr.Dataset, region: str) -> None:
    x = ds["x"].values
    y = ds["y"].values
    dx = float(np.nanmedian(np.diff(x))) if len(x) > 1 else 1.0
    dy = float(np.nanmedian(np.diff(y))) if len(y) > 1 else 1.0

    if region == "puget_sound":
        xpad, ypad = 1.6 * abs(dx), 1.8 * abs(dy)
    else:
        xpad, ypad = 0.8 * abs(dx), 0.8 * abs(dy)

    ax.set_xlim(float(np.nanmin(x)) - xpad, float(np.nanmax(x)) + xpad)
    ax.set_ylim(float(np.nanmin(y)) - ypad, float(np.nanmax(y)) + ypad)


def get_count_cmap():
    base = plt.cm.OrRd(np.linspace(0.25, 1.0, 13))
    colors = np.vstack([np.array([[1.0, 1.0, 1.0, 1.0]]), base])
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 14.5, 1), ncolors=cmap.N)
    return cmap, norm


def plot_count_map(
    region_results: dict[str, xr.Dataset],
    *,
    output_dir: Path,
    variable: str,
    dpi: int,
) -> Path:
    """Create the final two-panel paper map for PS and SH."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.6, 5.0),
        constrained_layout=False,
        gridspec_kw={"width_ratios": [0.82, 1.18]},
    )

    cmap, norm = get_count_cmap()
    mappable = None

    for ax, region, panel_letter in zip(axes, REGIONS, ("a", "b")):
        ds = region_results[region]
        mappable = ax.pcolormesh(
            ds["x"].values,
            ds["y"].values,
            ds["better_week_count"].values,
            shading="auto",
            cmap=cmap,
            norm=norm,
        )
        draw_huc6_outline(ax, region, ds)
        set_panel_limits(ax, ds, region)

        ax.set_title(REGION_LABELS[region], fontsize=17, fontweight="bold", pad=10)
        ax.text(
            0.02,
            0.98,
            panel_letter,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=18,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")

    fig.subplots_adjust(bottom=0.22, right=0.985, left=0.035, top=0.93, wspace=0.02)

    cax = fig.add_axes([0.22, 0.10, 0.56, 0.035])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.set_label(
        "Number of forecast weeks (1–13) with significant improvement over DP",
        fontsize=14,
        fontweight="bold",
        labelpad=8,
    )
    cbar.set_ticks(np.arange(0, 14, 1))
    cbar.ax.tick_params(labelsize=11)

    out_path = output_dir / f"figure4_{variable}_count_of_better_weeks_PS_SH.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create paper Figure 4.")
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=DEFAULT_STATS_DIR,
        help="Directory containing paired squared-error NetCDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("FIGURE_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR))),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=int(os.environ.get("FIGURE_DPI", "400")),
    )
    parser.add_argument("--variable", default=VARIABLE)
    parser.add_argument("--n-lags", type=int, default=N_LAGS)
    parser.add_argument("--fdr-q", type=float, default=FDR_Q)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats_dir = args.stats_dir.resolve()

    region_results: dict[str, xr.Dataset] = {}
    try:
        for region in REGIONS:
            paired_path = stats_dir / f"{region}_{args.variable}_paired_squared_error.nc"
            if not paired_path.exists():
                raise FileNotFoundError(
                    f"Missing paired-error input: {paired_path}\n"
                    "Run scripts/calculate_gridcell_paired_errors.py first."
                )

            print(f"Processing {region}: {paired_path}")
            region_results[region] = compute_region_better_week_count(
                paired_path,
                variable=args.variable,
                n_lags=args.n_lags,
                fdr_q=args.fdr_q,
            )

        plot_count_map(
            region_results,
            output_dir=args.output_dir,
            variable=args.variable,
            dpi=args.dpi,
        )
    finally:
        for ds in region_results.values():
            ds.close()


if __name__ == "__main__":
    main()

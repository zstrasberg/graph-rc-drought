#!/usr/bin/env python3
"""Create directional-skill figures from directional hit-rate NetCDF/CSV outputs."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.stats import ttest_1samp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import FINAL_GRC_FORECAST_ROOT, FIGURES_ROOT, PAPER_FIGURES_ROOT

DEFAULT_REGIONS = [
    "san_joaquin", "rio_grande_elephant_butte", "puget_sound",
    "white_yampa", "smoky_hill",
]
DEFAULT_FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT

BASE_DIR = REPO_ROOT
COLOR_CONFIG_PATH = BASE_DIR / "src" / "configs" / "region_colors.yaml"

DEFAULT_SECOND_DRAFT_ROOT = FIGURES_ROOT / "diagnostics" / "directional_skill"

with open(COLOR_CONFIG_PATH, "r") as f:
    _color_cfg = yaml.safe_load(f)

REGION_COLORS = {
    region: _color_cfg["regions"][region]["color"]
    for region in DEFAULT_REGIONS
}

REGION_LABELS = {
    region: _color_cfg["regions"][region]["label"]
    for region in DEFAULT_REGIONS
}

DP_COLOR = "#4D4D4D"
SEASON_LABELS = [
    "Overall", "Jan Forecast Starts", "Apr Forecast Starts",
    "Jul Forecast Starts", "Oct Forecast Starts",
]
CLASS_LABELS = {-1: "Drying", 1: "Wetting"}
CLASS_SHORT = {-1: "drying", 1: "wetting"}
FIGURE_DPI = 400


def title(region: str) -> str:
    return REGION_LABELS.get(region, region.replace("_", " ").title())


def load_summary(input_root: Path, region: str, variable: str) -> pd.DataFrame:
    p = input_root / region / f"{region}_{variable}_directional_skill_summary_by_group_and_lag.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing summary CSV:\n{p}")
    return pd.read_csv(p)


def load_grid(input_root: Path, region: str, variable: str) -> xr.Dataset:
    p = input_root / region / f"{region}_{variable}_directional_skill_gridcell_by_forecast_and_lag.nc"
    if not p.exists():
        raise FileNotFoundError(f"Missing grid-cell NetCDF:\n{p}")
    return xr.open_dataset(p)


def plot_rates(df: pd.DataFrame, out: Path, region: str, variable: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()
    for ax, group in zip(axes, SEASON_LABELS):
        d = df[df.forecast_group == group].sort_values("forecast_week")
        if d.empty:
            ax.axis("off"); continue
        x = d.forecast_week
        ax.plot(x, d[f"{variable}_grc_directional_hit_rate"], marker="o", color=REGION_COLORS[region], label="Ensemble mean GRC")
        ax.plot(x, d[f"{variable}_dp_directional_hit_rate"], marker="o", linestyle="--", color=DP_COLOR, label="Damped persistence")
        ax.axhline(.5, linestyle="--", linewidth=1, alpha=.7)
        ax.set(xlim=(1,13), ylim=(0,1), xticks=np.arange(1,14), title=group,
               xlabel="Forecast week", ylabel="Directional hit rate")
        ax.grid(alpha=.3)
    axes[-1].axis("off")
    h,l = axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",ncol=2,frameon=False)
    fig.suptitle(
        f"{title(region)} | {variable} directional hit rates\nOverall and seasonal model-vs-DP comparison",
        y=.98, fontsize=16, fontweight="bold"
    )
    fig.tight_layout(rect=[.02,.02,.98,.92])
    fig.savefig(out,dpi=400,bbox_inches="tight")
    plt.close(fig)


def plot_diff(df: pd.DataFrame, out: Path, region: str, variable: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()
    for ax, group in zip(axes, SEASON_LABELS):
        d = df[df.forecast_group == group].sort_values("forecast_week")
        if d.empty:
            ax.axis("off"); continue
        diff = 100*(d[f"{variable}_grc_directional_hit_rate"] - d[f"{variable}_dp_directional_hit_rate"])
        ax.plot(d.forecast_week, diff, marker="o", color=REGION_COLORS[region])
        ax.axhline(0, linestyle="--", linewidth=1, alpha=.7)
        ax.set(xlim=(1,13), xticks=np.arange(1,14), title=group,
               xlabel="Forecast week", ylabel="GRC - DP (percentage points)")
        ax.grid(alpha=.3)
    axes[-1].axis("off")
    fig.suptitle(
        f"{title(region)} | {variable} directional skill difference\nEnsemble mean GRC minus damped persistence",
        y=.98, fontsize=16, fontweight="bold"
    )
    fig.tight_layout(rect=[.02,.02,.98,.94])
    fig.savefig(out,dpi=400,bbox_inches="tight")
    plt.close(fig)


def conditional_stats(ds: xr.Dataset, variable: str):
    obs = ds[f"{variable}_observed_direction_class"]
    grc = ds[f"{variable}_grc_directional_hit"]
    dp = ds[f"{variable}_dp_directional_hit"]
    valid = ds[f"{variable}_directional_valid_cell"] == 1
    spatial = tuple(d for d in obs.dims if d not in ("forecast_start_date","lag"))
    reduce = ("forecast_start_date",) + spatial
    out = {}
    for c in (-1,1):
        m = (obs == c) & valid
        den = m.sum(dim=reduce).values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = ((grc == 1) & m).sum(dim=reduce).values / den
            d = ((dp == 1) & m).sum(dim=reduce).values / den
        out[c] = (g,d,den)
    return out


def plot_conditional(ds: xr.Dataset, out: Path, region: str, variable: str) -> None:
    stats = conditional_stats(ds, variable)
    weeks = np.arange(1, ds.sizes["lag"]+1)
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    for ax,c in zip(axes,(-1,1)):
        g,d,n = stats[c]
        ax.plot(weeks,g,marker="o",color=REGION_COLORS[region],label="Ensemble mean GRC")
        ax.plot(weeks,d,marker="o",linestyle="--",color=DP_COLOR,label="Damped persistence")
        ax.set(xlim=(1,len(weeks)),ylim=(0,1),xticks=weeks,
               xlabel="Forecast week",ylabel="Conditional hit rate",
               title=f"Observed {CLASS_LABELS[c]}\n(mean n/week = {np.nanmean(n):.0f})")
        ax.grid(alpha=.3)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",ncol=2,frameon=False)
    fig.suptitle(
        f"{title(region)} | {variable} conditional directional hit rates\nConditioned on observed class",
        y=1.02, fontsize=16, fontweight="bold"
    )
    fig.tight_layout(rect=[.02,.02,.98,.9])
    fig.savefig(out,dpi=400,bbox_inches="tight")
    plt.close(fig)


def confusion(obs, pred, valid):
    out=np.zeros((2,2),dtype=int)
    for i,o in enumerate((-1,1)):
        for j,p in enumerate((-1,1)):
            out[i,j]=np.sum((obs==o)&(pred==p)&valid)
    return out


def plot_confusions(ds: xr.Dataset, out: Path, region: str, variable: str, weeks: list[int]) -> None:
    obs=ds[f"{variable}_observed_direction_class"].values
    gc=ds[f"{variable}_grc_direction_class"].values
    dc=ds[f"{variable}_dp_direction_class"].values
    valid=ds[f"{variable}_directional_valid_cell"].values==1
    fig,axes=plt.subplots(2,len(weeks),figsize=(4*len(weeks),8))
    if len(weeks)==1: axes=np.array([[axes[0]],[axes[1]]])
    labels=["Drying","Wetting"]
    for col,w in enumerate(weeks):
        li=w-1
        for row,(pred,name) in enumerate(((gc,"Ensemble mean GRC"),(dc,"DP"))):
            mat=confusion(obs[:,li],pred[:,li],valid[:,li])
            ax=axes[row,col]
            im=ax.imshow(mat,aspect="auto")
            ax.set(xticks=np.arange(2),yticks=np.arange(2),xticklabels=labels,yticklabels=labels,
                   xlabel="Predicted",ylabel="Observed",title=f"{name} | Week {w}")
            plt.setp(ax.get_xticklabels(),rotation=30,ha="right")
            for i in range(2):
                for j in range(2): ax.text(j,i,f"{mat[i,j]:,}",ha="center",va="center")
    fig.suptitle(
        f"{title(region)} | {variable} pooled confusion matrices\nAll starts and grid cells",
        y=.98, fontsize=16, fontweight="bold"
    )
    fig.tight_layout(rect=[.02,.02,.98,.94])
    fig.savefig(out,dpi=400,bbox_inches="tight")
    plt.close(fig)


def map_field(ds: xr.Dataset, variable: str, kind: str) -> xr.DataArray:
    valid=ds[f"{variable}_directional_valid_cell"]==1
    if kind in ("grc","dp"):
        a=ds[f"{variable}_{kind}_directional_hit"].where(valid)
        return a.where(a>=0).mean("forecast_start_date",skipna=True)
    if kind in (-1,1):
        obs=ds[f"{variable}_observed_direction_class"]
        return (((obs==kind)&valid).sum("forecast_start_date") / valid.sum("forecast_start_date"))
    raise ValueError(kind)


def plot_maps(da: xr.DataArray, out: Path, region: str, main_title: str, cbar: str, vmin=None, vmax=None, symmetric=False):
    n=da.sizes["lag"]; nc=4; nr=math.ceil(n/nc)
    fig,axes=plt.subplots(nr,nc,figsize=(4.1*nc,3.7*nr))
    axes=np.atleast_1d(axes).ravel()
    if symmetric:
        m=np.nanmax(np.abs(da.values)); vmin,vmax=-m,m
    im=None
    for i in range(n):
        ax=axes[i]
        im=ax.pcolormesh(da.x.values, da.y.values, da.isel(lag=i).values, shading="auto",vmin=vmin,vmax=vmax)
        ax.set(title=f"Week {i+1}",xlabel="x",ylabel="y")
    for ax in axes[n:]: ax.axis("off")
    fig.suptitle(f"{title(region)} | {main_title}", y=.995, fontsize=16, fontweight="bold")
    cb=fig.colorbar(im,ax=axes.tolist(),shrink=.92); cb.set_label(cbar)
    fig.tight_layout(rect=[.02,.02,.98,.97])
    fig.savefig(out,dpi=400,bbox_inches="tight")
    plt.close(fig)


def create(region: str, input_root: Path, output_root: Path, variable: str, weeks: list[int]):
    outdir=output_root/region; outdir.mkdir(parents=True,exist_ok=True)
    df=load_summary(input_root,region,variable)
    ds=load_grid(input_root,region,variable)
    print(f"Creating figures for {region}...")
    try:
        print(f"Creating figures for {region}...")
        plot_rates(df,outdir/f"{region}_{variable}_directional_hit_rate_overall_and_seasonal.png",region,variable)
        plot_diff(df,outdir/f"{region}_{variable}_directional_hit_rate_difference_overall_and_seasonal.png",region,variable)
        plot_conditional(ds,outdir/f"{region}_{variable}_conditional_hit_rate_by_observed_class.png",region,variable)
        plot_confusions(ds,outdir/f"{region}_{variable}_confusion_matrices_selected_weeks.png",region,variable,weeks)
        g=map_field(ds,variable,"grc"); d=map_field(ds,variable,"dp")
        plot_maps(g,outdir/f"{region}_{variable}_spatial_grc_hit_rate_maps.png",region,f"{variable} GRC mean directional hit rate by week","Hit rate",0,1)
        plot_maps(d,outdir/f"{region}_{variable}_spatial_dp_hit_rate_maps.png",region,f"{variable} DP mean directional hit rate by week","Hit rate",0,1)
        plot_maps(g-d,outdir/f"{region}_{variable}_spatial_skill_difference_maps.png",region,f"{variable} directional skill difference by week (GRC - DP)","Hit-rate difference",symmetric=True)
        for c in (-1,1):
            a=map_field(ds,variable,c)
            plot_maps(a,outdir/f"{region}_{variable}_spatial_observed_{CLASS_SHORT[c]}_fraction_maps.png",region,f"{variable} observed {CLASS_SHORT[c]} fraction by week","Fraction",0,1)
        print(f"Saved figures to: {outdir}")
    finally:
        ds.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--regions",nargs="+",default=DEFAULT_REGIONS)
    p.add_argument("--forecast-root",type=Path,default=DEFAULT_FORECAST_ROOT)
    p.add_argument("--input-root",type=Path,default=None)
    p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_SECOND_DRAFT_ROOT,
        help="Legacy output-root argument.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("FIGURE_OUTPUT_DIR", DEFAULT_SECOND_DRAFT_ROOT)),
        help="Final paper figure output directory.",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=int(os.environ.get("FIGURE_DPI", "400")),
        help="Output PNG DPI.",
    )
    p.add_argument("--variable",default="SPEI3")
    p.add_argument("--selected-weeks",nargs="+",type=int,default=[1,4,8,13])
    p.add_argument(
        "--skip-regional-diagnostics",
        action="store_true",
        help="Create only the paper summary figure.",
    )
    a=p.parse_args()

    if any(w<1 or w>13 for w in a.selected_weeks):
        raise ValueError("selected weeks must be 1–13")

    global FIGURE_DPI
    FIGURE_DPI = a.dpi

    inp = a.input_root or a.forecast_root / "directional_hit_rate"
    a.output_dir.mkdir(parents=True, exist_ok=True)

    # Final-paper workflow: create only the manuscript-facing summary figure.
    create_paper_summary_figure(
        inp,
        a.output_dir,
        a.variable,
    )



# ---------------------------------------------------------------------
# Binary Pierce Skill Score helpers
# ---------------------------------------------------------------------

def pierce_skill_score_by_lag(ds: xr.Dataset, variable: str, model: str) -> np.ndarray:
    """
    Compute the binary Pierce Skill Score (PSS) at each lead week.

    Binary classes:
        +1 = wetting
        -1 = drying

    Wetting is treated as the event:
        PSS = hit rate - false alarm rate
            = a/(a+c) - b/(b+d)

    Counts are pooled across all forecast starts and valid grid cells for
    each lead week.
    """
    if model not in {"grc", "dp"}:
        raise ValueError("model must be 'grc' or 'dp'")

    obs = ds[f"{variable}_observed_direction_class"]
    pred = ds[f"{variable}_{model}_direction_class"]
    valid = ds[f"{variable}_directional_valid_cell"] == 1

    spatial_dims = tuple(
        d for d in obs.dims
        if d not in ("forecast_start_date", "lag")
    )
    reduce_dims = ("forecast_start_date",) + spatial_dims

    obs_wet = obs == 1
    obs_dry = obs == -1
    pred_wet = pred == 1

    a = (obs_wet & pred_wet & valid).sum(dim=reduce_dims).values.astype(float)
    c = (obs_wet & (~pred_wet) & valid).sum(dim=reduce_dims).values.astype(float)
    b = (obs_dry & pred_wet & valid).sum(dim=reduce_dims).values.astype(float)
    d = (obs_dry & (~pred_wet) & valid).sum(dim=reduce_dims).values.astype(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        hit_rate = a / (a + c)
        false_alarm_rate = b / (b + d)
        pss = hit_rate - false_alarm_rate

    return pss


def pss_difference_by_lag(ds: xr.Dataset, variable: str) -> np.ndarray:
    """Return PSS_GRC - PSS_DP for each lead week."""
    return (
        pierce_skill_score_by_lag(ds, variable, "grc")
        - pierce_skill_score_by_lag(ds, variable, "dp")
    )


def pierce_skill_score_by_start_and_lag(
    ds: xr.Dataset,
    variable: str,
    model: str,
) -> np.ndarray:
    """
    Compute binary PSS separately for each forecast start and lead week.

    Returns
    -------
    ndarray
        Shape [forecast_start_date, lag].
    """
    if model not in {"grc", "dp"}:
        raise ValueError("model must be 'grc' or 'dp'")

    obs = ds[f"{variable}_observed_direction_class"]
    pred = ds[f"{variable}_{model}_direction_class"]
    valid = ds[f"{variable}_directional_valid_cell"] == 1

    spatial_dims = tuple(
        d for d in obs.dims
        if d not in ("forecast_start_date", "lag")
    )

    obs_wet = obs == 1
    obs_dry = obs == -1
    pred_wet = pred == 1

    a = (obs_wet & pred_wet & valid).sum(dim=spatial_dims).values.astype(float)
    c = (obs_wet & (~pred_wet) & valid).sum(dim=spatial_dims).values.astype(float)
    b = (obs_dry & pred_wet & valid).sum(dim=spatial_dims).values.astype(float)
    d = (obs_dry & (~pred_wet) & valid).sum(dim=spatial_dims).values.astype(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        hit_rate = a / (a + c)
        false_alarm_rate = b / (b + d)
        pss = hit_rate - false_alarm_rate

    return pss


def bh_fdr_mask(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """
    Benjamini-Hochberg FDR significance mask.

    NaN p-values are excluded. Returns a boolean array in the original order.
    """
    p = np.asarray(p_values, dtype=float)
    out = np.zeros(p.shape, dtype=bool)

    finite_idx = np.flatnonzero(np.isfinite(p))
    if finite_idx.size == 0:
        return out

    pf = p[finite_idx]
    order = np.argsort(pf)
    ranked = pf[order]

    thresholds = q * np.arange(1, len(ranked) + 1) / len(ranked)
    passed = ranked <= thresholds

    if not np.any(passed):
        return out

    k = np.max(np.flatnonzero(passed))
    cutoff = ranked[k]
    out[finite_idx] = pf <= cutoff
    return out


def pss_significance_by_lag(
    ds: xr.Dataset,
    variable: str,
    q: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Test whether mean start-wise DeltaPSS = PSS_GRC - PSS_DP is > 0.

    A one-sided one-sample t-test is performed independently at each lead
    week across forecast starts. Benjamini-Hochberg FDR correction is then
    applied across the 13 lead-week tests within the region.

    Returns
    -------
    significant : ndarray[bool]
        BH-FDR significant positive GRC-over-DP weeks.
    p_values : ndarray[float]
        Raw one-sided p-values.
    """
    grc = pierce_skill_score_by_start_and_lag(ds, variable, "grc")
    dp = pierce_skill_score_by_start_and_lag(ds, variable, "dp")
    delta = grc - dp

    p_values = np.full(delta.shape[1], np.nan, dtype=float)

    for j in range(delta.shape[1]):
        vals = delta[:, j]
        vals = vals[np.isfinite(vals)]

        if len(vals) < 2:
            continue

        # scipy's one-sided alternative directly tests mean(delta) > 0.
        res = ttest_1samp(vals, popmean=0.0, alternative="greater")
        p_values[j] = float(res.pvalue)

    significant = bh_fdr_mask(p_values, q=q)

    # Filled markers are reserved specifically for significant GRC > DP.
    mean_delta = np.nanmean(delta, axis=0)
    significant &= mean_delta > 0

    return significant, p_values

# ---------------------------------------------------------------------
# Paper summary figure
# ---------------------------------------------------------------------

PAPER_REGION_ORDER = [
    ("puget_sound", "PS"),
    ("rio_grande_elephant_butte", "RGEB"),
    ("san_joaquin", "SJ"),
    ("smoky_hill", "SH"),
    ("white_yampa", "WY"),
]


def load_overall_curve(input_root: Path, region: str, variable: str) -> pd.DataFrame:
    """Load weekly DeltaPSS and BH-FDR significance for one region."""
    ds = load_grid(input_root, region, variable)
    try:
        delta_pss = pss_difference_by_lag(ds, variable)
        significant, p_values = pss_significance_by_lag(
            ds,
            variable,
            q=0.05,
        )
    finally:
        ds.close()

    return pd.DataFrame(
        {
            "forecast_week": np.arange(1, len(delta_pss) + 1),
            "delta_pss": delta_pss,
            "significant": significant,
            "p_value": p_values,
        }
    )


def conditional_difference_stats(ds: xr.Dataset, variable: str):
    obs = ds[f"{variable}_observed_direction_class"]
    grc_hit = ds[f"{variable}_grc_directional_hit"]
    dp_hit = ds[f"{variable}_dp_directional_hit"]
    valid = ds[f"{variable}_directional_valid_cell"] == 1
    spatial = tuple(d for d in obs.dims if d not in ("forecast_start_date", "lag"))
    reduce = ("forecast_start_date",) + spatial

    out = {}

    denom_all = valid.sum(dim=reduce).values.astype(float)
    overall_grc = ((grc_hit == 1) & valid).sum(dim=reduce).values.astype(float) / denom_all
    overall_dp = ((dp_hit == 1) & valid).sum(dim=reduce).values.astype(float) / denom_all
    out["Overall"] = 100 * (overall_grc - overall_dp)

    for cls, label in [(-1, "Drying"), (1, "Wetting")]:
        mask = (obs == cls) & valid
        denom = mask.sum(dim=reduce).values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            grc = ((grc_hit == 1) & mask).sum(dim=reduce).values.astype(float) / denom
            dp = ((dp_hit == 1) & mask).sum(dim=reduce).values.astype(float) / denom
        out[label] = 100 * (grc - dp)

    return out



def mean_across_regions_significance(
    curves: pd.DataFrame,
    q: float = 0.05,
) -> pd.DataFrame:
    """
    Test whether the mean regional DeltaPSS is > 0 at each lead week.

    For each forecast week, the five regional pooled DeltaPSS values are the
    independent replicates. A one-sided one-sample t-test against zero is
    performed across regions, followed by Benjamini-Hochberg FDR correction
    across the 13 lead-week tests.

    Returns
    -------
    DataFrame with:
        forecast_week
        delta_pss
        p_value
        significant
    """
    rows = []

    for week, g in curves.groupby("forecast_week", sort=True):
        vals = g["delta_pss"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        mean_val = float(np.mean(vals)) if len(vals) else np.nan

        if len(vals) >= 2:
            res = ttest_1samp(
                vals,
                popmean=0.0,
                alternative="greater",
            )
            p_value = float(res.pvalue)
        else:
            p_value = np.nan

        rows.append(
            {
                "forecast_week": int(week),
                "delta_pss": mean_val,
                "p_value": p_value,
            }
        )

    out = pd.DataFrame(rows).sort_values("forecast_week").reset_index(drop=True)

    out["significant"] = bh_fdr_mask(
        out["p_value"].to_numpy(dtype=float),
        q=q,
    )

    # Filled markers mean specifically: significantly positive GRC > DP.
    out["significant"] &= out["delta_pss"] > 0

    return out


def create_paper_summary_figure(
    input_root: Path,
    output_root: Path,
    variable: str,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)

    curve_frames = []
    heatmap_rows = {
        "Overall": [],
        "Wetting": [],
        "Drying": [],
    }
    region_labels = []

    for region, short_label in PAPER_REGION_ORDER:
        curve_df = load_overall_curve(
            input_root,
            region,
            variable,
        )
        curve_df["region"] = region
        curve_df["region_label"] = short_label
        curve_frames.append(curve_df)

        ds = load_grid(
            input_root,
            region,
            variable,
        )
        try:
            stats = conditional_difference_stats(
                ds,
                variable,
            )

            # Panel B final version:
            #   * weeks 1-9 only
            #   * Overall row = raw DeltaPSS
            #   * Wetting/Drying rows = conditional hit-rate differences
            #   * ALL rows on the same fractional GRC-DP scale
            delta_pss = pss_difference_by_lag(
                ds,
                variable,
            )
        finally:
            ds.close()

        region_labels.append(short_label)

        heatmap_rows["Overall"].append(
            float(
                np.nanmean(
                    delta_pss[:9]
                )
            )
        )
        heatmap_rows["Wetting"].append(
            float(
                np.nanmean(
                    stats["Wetting"][:9]
                ) / 100.0
            )
        )
        heatmap_rows["Drying"].append(
            float(
                np.nanmean(
                    stats["Drying"][:9]
                ) / 100.0
            )
        )

    curves = pd.concat(
        curve_frames,
        ignore_index=True,
    )

    mean_curve = mean_across_regions_significance(
        curves,
        q=0.05,
    )

    heatmap_df = pd.DataFrame(
        index=[
            "Overall",
            "Wetting",
            "Drying",
        ],
        columns=["Overall"] + region_labels,
        dtype=float,
    )

    for row_name in [
        "Overall",
        "Wetting",
        "Drying",
    ]:
        heatmap_df.loc[
            row_name,
            "Overall",
        ] = np.nanmean(
            heatmap_rows[row_name]
        )

    for idx, region_label in enumerate(
        region_labels
    ):
        for row_name in [
            "Overall",
            "Wetting",
            "Drying",
        ]:
            heatmap_df.loc[
                row_name,
                region_label,
            ] = heatmap_rows[
                row_name
            ][idx]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.5, 6.2),
        gridspec_kw={
            "width_ratios": [1.35, 1]
        },
    )

    # -----------------------------------------------------------------
    # Panel A: regional DeltaPSS curves with BH-FDR significance markers
    # -----------------------------------------------------------------
    for region, short_label in PAPER_REGION_ORDER:
        d = (
            curves[
                curves["region"] == region
            ]
            .sort_values("forecast_week")
        )

        color = REGION_COLORS[region]

        # Line only; markers are drawn separately so significance can be
        # represented by filled vs open circles.
        ax1.plot(
            d["forecast_week"],
            d["delta_pss"],
            linewidth=1.8,
            linestyle="--",
            alpha=0.85,
            color=color,
            label=short_label,
        )

        sig = d["significant"].to_numpy(
            dtype=bool
        )

        x = d["forecast_week"].to_numpy()
        y = d["delta_pss"].to_numpy(
            dtype=float
        )

        # Not significant (or GRC not significantly better): open circle.
        ax1.scatter(
            x[~sig],
            y[~sig],
            s=38,
            facecolors="white",
            edgecolors=color,
            linewidths=1.4,
            zorder=4,
        )

        # Significant GRC > DP after BH-FDR: filled circle.
        ax1.scatter(
            x[sig],
            y[sig],
            s=38,
            facecolors=color,
            edgecolors=color,
            linewidths=1.0,
            zorder=5,
        )

    # Mean-across-regions curve is intentionally drawn above every regional
    # curve and marker.
    ax1.plot(
        mean_curve["forecast_week"],
        mean_curve["delta_pss"],
        color="black",
        linewidth=3.6,
        label="Mean",
        zorder=20,
    )

    mean_sig = mean_curve["significant"].to_numpy(dtype=bool)
    mean_x = mean_curve["forecast_week"].to_numpy()
    mean_y = mean_curve["delta_pss"].to_numpy(dtype=float)

    # Open black circles: mean not significant after BH-FDR.
    ax1.scatter(
        mean_x[~mean_sig],
        mean_y[~mean_sig],
        s=52,
        facecolors="white",
        edgecolors="black",
        linewidths=1.7,
        zorder=21,
    )

    # Filled black circles: mean significantly > 0 after BH-FDR.
    ax1.scatter(
        mean_x[mean_sig],
        mean_y[mean_sig],
        s=52,
        facecolors="black",
        edgecolors="black",
        linewidths=1.2,
        zorder=22,
    )

    ax1.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )
    ax1.set_xlim(1, 13)
    ax1.set_xticks(
        np.arange(1, 14)
    )
    ax1.grid(alpha=0.3)
    ax1.set_xlabel(
        "Forecast week",
        fontsize=15,
        fontweight="bold",
    )
    ax1.set_ylabel(
        r"$\Delta$PSS (GRC - DP)",
        fontsize=15,
        fontweight="bold",
    )
    ax1.text(
        -0.10, 1.03, "a",
        transform=ax1.transAxes,
        ha="left", va="bottom",
        fontsize=20, fontweight="bold",
    )
    ax1.tick_params(axis="both", labelsize=12)

    # Region/mean legend.
    region_legend = ax1.legend(
        frameon=True,
        ncol=2,
        loc="best",
        fontsize=11,
    )
    ax1.add_artist(region_legend)

    # Significance-marker legend.
    marker_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="0.35",
            markeredgecolor="0.35",
            markersize=6,
            label="Significantly better (BH-FDR)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="0.35",
            markersize=6,
            label="Not significant",
        ),
    ]

    ax1.legend(
        handles=marker_handles,
        frameon=True,
        loc="lower left",
        fontsize=10,
    )

    # -----------------------------------------------------------------
    # Panel B: final v3 definition
    # -----------------------------------------------------------------
    vals = heatmap_df.values.astype(
        float
    )
    max_abs = np.nanmax(
        np.abs(vals)
    )

    im = ax2.imshow(
        vals,
        aspect="auto",
        cmap="RdYlBu_r",
        vmin=-max_abs,
        vmax=max_abs,
    )

    ax2.set_xticks(
        np.arange(
            len(
                heatmap_df.columns
            )
        )
    )
    ax2.set_xticklabels(
        heatmap_df.columns
    )
    ax2.set_yticks(
        np.arange(
            len(
                heatmap_df.index
            )
        )
    )
    ax2.set_yticklabels(
        heatmap_df.index
    )

    ax2.text(
        -0.10, 1.03, "b",
        transform=ax2.transAxes,
        ha="left", va="bottom",
        fontsize=20, fontweight="bold",
    )
    ax2.set_xlabel(
        "Region",
        fontsize=15,
        fontweight="bold",
    )
    ax2.set_ylabel(
        "Condition",
        fontsize=15,
        fontweight="bold",
    )
    ax2.tick_params(axis="both", labelsize=12)

    for i in range(
        vals.shape[0]
    ):
        for j in range(
            vals.shape[1]
        ):
            ax2.text(
                j,
                i,
                f"{vals[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=12,
            )

    cbar = fig.colorbar(
        im,
        ax=ax2,
        shrink=0.92,
    )
    cbar.set_label(
        "Difference (GRC - DP)",
        fontsize=13,
        fontweight="bold",
    )
    cbar.ax.tick_params(labelsize=11)

    fig.tight_layout(
        rect=[0.02, 0.02, 0.98, 0.98]
    )

    outpath = output_root / f"figure7_{variable}_directional_skill_summary.png"

    fig.savefig(
        outpath,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved paper summary figure to: {outpath}"
    )

    # Also save the underlying panel-A significance values for reproducibility.
    sig_out = (
        output_root.parent
        / "data"
        / f"{variable}_directional_skill_panelA_significance.csv"
    )
    sig_out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    regional_sig = curves[
        [
            "region",
            "region_label",
            "forecast_week",
            "delta_pss",
            "p_value",
            "significant",
        ]
    ].copy()
    regional_sig["series"] = "region"

    mean_sig_out = mean_curve[
        [
            "forecast_week",
            "delta_pss",
            "p_value",
            "significant",
        ]
    ].copy()
    mean_sig_out["region"] = "mean_across_regions"
    mean_sig_out["region_label"] = "Mean across regions"
    mean_sig_out["series"] = "mean_across_regions"

    sig_columns = [
        "series",
        "region",
        "region_label",
        "forecast_week",
        "delta_pss",
        "p_value",
        "significant",
    ]

    pd.concat(
        [
            regional_sig[sig_columns],
            mean_sig_out[sig_columns],
        ],
        ignore_index=True,
    ).to_csv(
        sig_out,
        index=False,
    )

    return outpath



if __name__=="__main__": main()
#!/usr/bin/env python
"""
Create the paper-ready Figure 5: feature importance and dominant hydroclimate
PCA structure.

This version is simplified for the manuscript:
- saves ONLY the paper figure
- removes the overall figure title
- uses region abbreviations (PS, RGEB, SJ, SH, WY)
- uses larger text throughout
- removes subplot titles
- uses horizontal colorbars below Panels A and B
- uses 2 significant figures in Panel A annotations
- supports external output directory and DPI

Run from repo root, e.g.
    python scripts/figure5_create_PCA_and_feature_importance_figures.py \
        --output-dir figures/paper \
        --dpi 400
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, spearmanr
import torch

# ------------------------------------------------------------
# Repo / import setup
# ------------------------------------------------------------
repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.networks.dataloaders_3options import LoadDataset
from src.paths import PAPER_FIGURES_ROOT, result_input_path

# ------------------------------------------------------------
# User settings / constants
# ------------------------------------------------------------
results_root = result_input_path("feature_combo_results_clim_anom_final")
results_path = results_root / "feature_combo_target_nrmse_detail_5regions_logs_added.csv"
regional_results_root = results_root / "by_region"

target_var = "SPEI3"

regions = [
    "puget_sound",
    "rio_grande_elephant_butte",
    "san_joaquin",
    "smoky_hill",
    "white_yampa",
]

region_titles = {
    "puget_sound": "Puget Sound",
    "rio_grande_elephant_butte": "Rio Grande--Elephant Butte",
    "san_joaquin": "San Joaquin",
    "smoky_hill": "Smoky Hill",
    "white_yampa": "White--Yampa",
}

region_abbrev = {
    "puget_sound": "PS",
    "rio_grande_elephant_butte": "RGEB",
    "san_joaquin": "SJ",
    "smoky_hill": "SH",
    "white_yampa": "WY",
}

feature_labels = {
    "PREC_ACC_NC": r"$P$",
    "PET": "PET",
    "T2": r"$T_{2\,\mathrm{m}}$",
    "PSFC": r"$P_s$",
    "NET_RADIATION": r"$R_n$",
    "MLCAPE": "MLCAPE",
    "WIND_2M": r"$U_{2\,\mathrm{m}}$",
    "VPD": "VPD",
    "SNOW": "SWE",
    "SMOIS_TOP_1M": r"$\theta_{1\,\mathrm{m}}$",
    "HGT": r"$z$",
    "NINO34_13week": r"Niño3.4$_{13}$",
    "AMO_26week": r"AMO$_{26}$",
    "PDO_26week": r"PDO$_{26}$",
}

var_names = [
    "PREC_ACC_NC",
    "SMOIS_TOP_1M",
    "VPD",
    "PET",
    "SNOW",
    "WIND_2M",
    "NINO34_13week",
    "PDO_26week",
    "AMO_26week",
    "NET_RADIATION",
    "T2",
    "HGT",
    "PSFC",
    "MLCAPE",
]

start_date = "1980-01-01"
end_date = "2024-10-06"
n_rollout_weeks = 13

normalization_methods: Optional[dict[str, str]] = {
    "PREC_ACC_NC": "clim_anom",
    "SMOIS_TOP_1M": "clim_anom",
    "VPD": "clim_anom",
    "PET": "clim_anom",
    "SNOW": "clim_anom",
    "WIND_2M": "clim_anom",
    "NINO34_13week": "global",
    "PDO_26week": "global",
    "AMO_26week": "global",
    "NET_RADIATION": "clim_anom",
    "T2": "clim_anom",
    "HGT": "global",
    "PSFC": "clim_anom",
    "MLCAPE": "clim_anom",
}
default_normalization = "gridcell"
use_clim_anom = False

n_pcs = 5
n_pca_sample = 100_000
random_seed = 0
pc1_positive_anchor_features = ["VPD", "PET", "T2"]

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def pretty_region_name(region: str) -> str:
    return region_titles.get(region, region.replace("_", " ").title())


def short_region_name(region: str) -> str:
    return region_abbrev.get(region, region)


def pretty_feature_name(feature: str) -> str:
    return feature_labels.get(feature, feature)


def add_panel_label(ax, label: str, x: float = -0.10, y: float = 1.03):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=18,
        fontweight="bold",
    )


def annotate_heatmap(ax, data: pd.DataFrame, fmt: str = ".2f", fontsize: int = 9):
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data.iloc[i, j]
            if pd.notna(val):
                ax.text(
                    j,
                    i,
                    f"{val:{fmt}}",
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color="black",
                )


def plot_heatmap_on_ax(
    *,
    fig,
    ax,
    cax,
    data: pd.DataFrame,
    cbar_label: str,
    cmap: str,
    fmt: str = ".2f",
    xlabel: str = "",
    ylabel: str = "",
    center_zero: bool = False,
    annotate: bool = True,
    annotation_fontsize: int = 9,
    xtick_fontsize: int = 11,
    ytick_fontsize: int = 11,
    label_fontsize: int = 14,
    cbar_tick_fontsize: int = 11,
    cbar_label_fontsize: int = 12,
):
    values = data.values.astype(float)

    if center_zero:
        absmax = np.nanmax(np.abs(values))
        vmin, vmax = -absmax, absmax
    else:
        vmin = np.nanmin(values)
        vmax = np.nanmax(values)

    im = ax.imshow(values, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)

    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_xticklabels(data.columns, rotation=45, ha="right", fontsize=xtick_fontsize)

    ax.set_yticks(np.arange(data.shape[0]))
    ax.set_yticklabels(data.index, fontsize=ytick_fontsize)

    if annotate:
        annotate_heatmap(ax, data, fmt=fmt, fontsize=annotation_fontsize)

    ax.set_xlabel(xlabel, fontsize=label_fontsize, fontweight="bold", labelpad=6)
    ax.set_ylabel(ylabel, fontsize=label_fontsize, fontweight="bold", labelpad=6)

    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label(cbar_label, fontsize=cbar_label_fontsize, fontweight="bold", labelpad=6)
    cbar.ax.tick_params(labelsize=cbar_tick_fontsize)
    return im

# ------------------------------------------------------------
# Feature importance calculations
# ------------------------------------------------------------

def load_feature_combo_results() -> pd.DataFrame:
    """
    Load the canonical five-region feature-combination results.

    Prefer the reproducible per-region outputs created by
    scripts/run_feature_combos_clim_anom.py + 07_feature_combo_experiments.sbatch.
    If those have not been regenerated, fall back to the historical combined
    five-region CSV used for the submitted-paper analysis.
    """
    regional_paths = [
        regional_results_root / region / "feature_combo_target_nrmse_detail.csv"
        for region in regions
    ]

    if all(path.exists() for path in regional_paths):
        return pd.concat(
            [pd.read_csv(path) for path in regional_paths],
            ignore_index=True,
        )

    if results_path.exists():
        return pd.read_csv(results_path)

    missing = [str(path) for path in regional_paths if not path.exists()]
    raise FileNotFoundError(
        "Could not find either the historical combined feature-combo CSV or "
        "a complete set of five canonical per-region CSVs.\n"
        f"Historical combined file: {results_path}\n"
        "Missing per-region files:\n  " + "\n  ".join(missing)
    )


def make_feature_delta_heatmaps() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_feature_combo_results()
    spei_df = df[df["target_var"] == target_var].copy()

    required_cols = {"region", "end_date", "seed", "combo_name", "n_features", "target_nrmse"}
    missing = required_cols - set(spei_df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    baseline = (
        spei_df[spei_df["combo_name"] == target_var]
        [["region", "end_date", "seed", "target_nrmse"]]
        .rename(columns={"target_nrmse": "baseline_nrmse"})
        .copy()
    )

    model_rows = spei_df[spei_df["combo_name"] != target_var].copy()
    model_rows = model_rows.merge(
        baseline,
        on=["region", "end_date", "seed"],
        how="left",
        validate="many_to_one",
    )
    model_rows["delta_nrmse"] = model_rows["baseline_nrmse"] - model_rows["target_nrmse"]

    combo_delta = (
        model_rows
        .groupby(["region", "combo_name", "n_features"], as_index=False)["delta_nrmse"]
        .mean()
        .rename(columns={"delta_nrmse": "mean_delta_nrmse"})
    )

    combo_delta["included_features"] = combo_delta["combo_name"].str.split("__")
    combo_feature_rows = (
        combo_delta
        .explode("included_features")
        .rename(columns={"included_features": "included_feature"})
    )

    combo_feature_rows = combo_feature_rows[
        (combo_feature_rows["included_feature"] != target_var)
        & (combo_feature_rows["included_feature"].isin(var_names))
    ].copy()

    combo_feature_rows["model_type"] = np.select(
        [combo_feature_rows["n_features"] == 2, combo_feature_rows["n_features"] == 3],
        ["single_predictor", "two_predictor"],
        default="other",
    )

    summary_rows = []
    for region in regions:
        region_df = combo_feature_rows[combo_feature_rows["region"] == region]
        for feature in var_names:
            feat_df = region_df[region_df["included_feature"] == feature]
            singles = feat_df.loc[feat_df["model_type"] == "single_predictor", "mean_delta_nrmse"]
            pairs = feat_df.loc[feat_df["model_type"] == "two_predictor", "mean_delta_nrmse"]
            single_delta = float(singles.iloc[0])
            pair_mean_delta = float(pairs.mean())
            weighted_delta = (1.0 / 3.0) * single_delta + (2.0 / 3.0) * pair_mean_delta
            summary_rows.append({
                "region": region,
                "feature": feature,
                "weighted_delta_nrmse": weighted_delta,
            })

    feature_summary = pd.DataFrame(summary_rows)
    weighted_heatmap = feature_summary.pivot(index="feature", columns="region", values="weighted_delta_nrmse")
    weighted_heatmap = weighted_heatmap[[r for r in regions if r in weighted_heatmap.columns]]
    weighted_heatmap["Average"] = weighted_heatmap.mean(axis=1)
    weighted_heatmap = weighted_heatmap.sort_values("Average", ascending=False)

    return weighted_heatmap, feature_summary

# ------------------------------------------------------------
# PCA computation
# ------------------------------------------------------------

def load_standardized_region_matrix(region: str, variables: list[str]) -> tuple[np.ndarray, int]:
    dataset = LoadDataset(
        region=region,
        var_names=variables,
        start_date=start_date,
        end_date=end_date,
        n_rollout_weeks=n_rollout_weeks,
        use_clim_anom=use_clim_anom,
        normalization_methods=normalization_methods,
        default_normalization=default_normalization,
    )

    dat = torch.cat([dataset.X, dataset.Y[-1:].clone()], dim=0).cpu().numpy()
    fit_end = len(dataset.X) - n_rollout_weeks
    return dat, fit_end


def sample_rows_for_pca(X2d: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    if X2d.shape[0] <= max_rows:
        return X2d
    idx = rng.choice(X2d.shape[0], size=max_rows, replace=False)
    return X2d[idx, :]


def align_pc1_sign(loadings: pd.Series) -> float:
    anchor_vals = []
    for feat in pc1_positive_anchor_features:
        if feat in loadings.index:
            anchor_vals.append(loadings.loc[feat])
    if not anchor_vals:
        return 1.0
    return 1.0 if np.nanmean(anchor_vals) >= 0 else -1.0


def make_pca_outputs(feature_delta_heatmap: pd.DataFrame):
    rng = np.random.default_rng(random_seed)
    loadings_rows = []
    variance_rows = []

    for region in regions:
        dat, fit_end = load_standardized_region_matrix(region, var_names)
        fit_dat = dat[:fit_end, :, :]
        fit_dat = np.transpose(fit_dat, (0, 2, 1))
        fit_2d = fit_dat.reshape(-1, fit_dat.shape[-1])
        valid = np.all(np.isfinite(fit_2d), axis=1)
        fit_2d = fit_2d[valid]
        fit_2d = sample_rows_for_pca(fit_2d, n_pca_sample, rng)

        pca = PCA(n_components=min(n_pcs, fit_2d.shape[1]), random_state=random_seed)
        pca.fit(fit_2d)
        # Component coefficients scaled by sqrt(explained variance).
        # With standardized variables, these are correlation-like PCA loadings.
        loadings = (
            pca.components_.T
            * np.sqrt(pca.explained_variance_)
        )

        explained = pca.explained_variance_ratio_

        pc1_loadings = pd.Series(
            loadings[:, 0],
            index=var_names,
        )
        sign = align_pc1_sign(pc1_loadings)

        for pc_idx in range(loadings.shape[1]):
            for feat, loading in zip(var_names, loadings[:, pc_idx]):
                loadings_rows.append({
                    "region": region,
                    "pc": f"PC{pc_idx + 1}",
                    "feature": feat,
                    "loading": loading,
                    "aligned_loading": sign * loading if pc_idx == 0 else loading,
                })

            variance_rows.append({
                "region": region,
                "pc": f"PC{pc_idx + 1}",
                "explained_variance_ratio": explained[pc_idx],
            })

    loadings_all = pd.DataFrame(loadings_rows)
    variance_all = pd.DataFrame(variance_rows)

    pc1_aligned = (
        loadings_all[loadings_all["pc"] == "PC1"]
        [["region", "feature", "aligned_loading"]]
        .rename(columns={"aligned_loading": "PC1_aligned"})
    )

    pc1_heatmap = pc1_aligned.pivot(index="feature", columns="region", values="PC1_aligned")
    pc1_heatmap = pc1_heatmap[[r for r in regions if r in pc1_heatmap.columns]]
    pc1_heatmap["Average"] = pc1_heatmap.mean(axis=1)
    pc1_heatmap = pc1_heatmap.loc[feature_delta_heatmap.index]

    delta_vs_pc1 = pd.DataFrame({
        "feature": feature_delta_heatmap.index,
        "avg_delta_nrmse": feature_delta_heatmap["Average"].values,
        "avg_pc1_loading": pc1_heatmap["Average"].values,
    })
    delta_vs_pc1["abs_avg_pc1_loading"] = delta_vs_pc1["avg_pc1_loading"].abs()

    return pc1_heatmap, variance_all, delta_vs_pc1

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------

def make_figure_5(*, out_dir: Path, dpi: int):
    weighted_heatmap, _feature_summary = make_feature_delta_heatmaps()
    pc1_heatmap, variance_all, delta_vs_pc1 = make_pca_outputs(weighted_heatmap)

    delta_plot = weighted_heatmap.copy()
    delta_plot.columns = [short_region_name(c) if c != "Average" else "Mean" for c in delta_plot.columns]
    delta_plot.index = [pretty_feature_name(f) for f in delta_plot.index]

    pc1_plot = pc1_heatmap.copy()
    pc1_plot.index = [pretty_feature_name(f) for f in pc1_plot.index]

    pc1_var_by_region = (
        variance_all.loc[variance_all["pc"] == "PC1"]
        .set_index("region")["explained_variance_ratio"]
    )
    pc1_mean_var = pc1_var_by_region.mean()

    pc1_plot.columns = [
        (f"{short_region_name(c)}\n{100 * pc1_var_by_region.loc[c]:.1f}%" if c != "Average" else f"Mean\n{100 * pc1_mean_var:.1f}%")
        for c in pc1_heatmap.columns
    ]

    fig = plt.figure(figsize=(20, 8.3), dpi=150)

    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        height_ratios=[20, 1.5],
        width_ratios=[1.35, 1.35, 1.00],
        wspace=0.32,
        hspace=0.28,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    cax_a = fig.add_subplot(gs[1, 0])
    cax_b = fig.add_subplot(gs[1, 1])

    add_panel_label(ax_a, "a")
    plot_heatmap_on_ax(
        fig=fig,
        ax=ax_a,
        cax=cax_a,
        data=delta_plot,
        cbar_label="Feature importance (delta nRMSE)",
        cmap="coolwarm",
        fmt=".2f",
        ylabel="Predictor",
        center_zero=True,
        annotate=True,
        annotation_fontsize=8,
        xtick_fontsize=12,
        ytick_fontsize=12,
        label_fontsize=14,
        cbar_tick_fontsize=11,
        cbar_label_fontsize=12,
    )

    add_panel_label(ax_b, "b")
    plot_heatmap_on_ax(
        fig=fig,
        ax=ax_b,
        cax=cax_b,
        data=pc1_plot,
        cbar_label="PC1 loading",
        cmap="coolwarm",
        fmt=".2f",
        center_zero=True,
        annotate=True,
        annotation_fontsize=8,
        xtick_fontsize=12,
        ytick_fontsize=12,
        label_fontsize=14,
        cbar_tick_fontsize=11,
        cbar_label_fontsize=12,
    )
    ax_b.set_ylabel("")

    add_panel_label(ax_c, "c")
    x_vals = delta_vs_pc1["abs_avg_pc1_loading"].to_numpy()
    y_vals = delta_vs_pc1["avg_delta_nrmse"].to_numpy()

    ax_c.scatter(
        x_vals,
        y_vals,
        s=55,
        alpha=0.9,
        color="black",
        edgecolor="black",
        linewidth=0.6,
        zorder=3,
    )

    slope, intercept = np.polyfit(x_vals, y_vals, 1)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 200)
    y_line = slope * x_line + intercept
    ax_c.plot(x_line, y_line, color="red", linewidth=1.6, alpha=0.9, zorder=2)

    x_range = x_vals.max() - x_vals.min()
    y_range = y_vals.max() - y_vals.min()
    x_offset = 0.02 * x_range if x_range > 0 else 0.005
    y_offset = 0.02 * y_range if y_range > 0 else 0.002

    for _, row in delta_vs_pc1.iterrows():
        ax_c.text(
            row["abs_avg_pc1_loading"] + x_offset,
            row["avg_delta_nrmse"] + y_offset,
            pretty_feature_name(row["feature"]),
            fontsize=10,
        )

    pearson_r, pearson_p = pearsonr(x_vals, y_vals)
    spearman_r, spearman_p = spearmanr(x_vals, y_vals)
    ax_c.text(
        0.03,
        0.97,
        (
            f"Pearson r = {pearson_r:.2f}, p = {pearson_p:.3f}\n"
            f"Spearman ρ = {spearman_r:.2f}, p = {spearman_p:.3f}"
        ),
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "0.7",
            "alpha": 0.95,
        },
    )

    ax_c.axhline(0.0, linewidth=1.0, alpha=0.6, linestyle="--", color="0.35")
    ax_c.set_xlabel(r"Mean $|$PC1 loading$|$", fontsize=14, fontweight="bold")
    ax_c.set_ylabel(r"Mean $\Delta$ nRMSE", fontsize=14, fontweight="bold")
    ax_c.grid(True, alpha=0.3)
    ax_c.tick_params(axis="both", labelsize=12)

    x_min, x_max = x_vals.min(), x_vals.max()
    y_min, y_max = y_vals.min(), y_vals.max()
    x_pad = 0.08 * (x_max - x_min) if x_max > x_min else 0.02
    y_pad = 0.08 * (y_max - y_min) if y_max > y_min else 0.01
    ax_c.set_xlim(max(0, x_min - x_pad), x_max + 3 * x_pad)
    ax_c.set_ylim(y_min - y_pad, y_max + 3 * y_pad)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "figure5_feature_importance_and_pca.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

# ------------------------------------------------------------
# CLI / main
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Create paper Figure 5.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PAPER_FIGURES_ROOT,
        help="Directory for the output figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=400,
        help="PNG output DPI.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Repo root: {repo_root}")
    print(f"Output directory: {args.output_dir}")
    print(f"DPI: {args.dpi}")
    make_figure_5(out_dir=args.output_dir, dpi=args.dpi)
    print("Done.")


if __name__ == "__main__":
    main()

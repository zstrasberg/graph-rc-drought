from pathlib import Path
import argparse
import sys
import itertools
import random

import numpy as np
import pandas as pd
import torch


# ------------------------------------------------------------
# 0. Path setup
# ------------------------------------------------------------
repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.hparam_opt.experiment_clim_anom import Experiment, ExperimentConfig
from src.paths import RESULTS_ROOT


# ------------------------------------------------------------
# 1. User settings
# ------------------------------------------------------------

REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "white_yampa",
    "smoky_hill",
    "puget_sound",
]

END_DATES_CSV = repo_root / "src/configs/hparam_opt_periods_3mo.csv"

DEFAULT_SAVE_DIR = RESULTS_ROOT / "feature_combo_results_clim_anom_final"

# Required variable, always included in every combo
REQUIRED_VARS = ["SPEI3"]

# Variable used to rank feature combinations
TARGET_VAR = "SPEI3"

# Total number of variables in the model.
# [3] means SPEI3 + every possible pair of candidate predictors.
N_FEATURES_LIST = [1, 2, 3]

SEEDS = [0]

# Candidate variables.
# Do not include SPEI3 here if it is already in REQUIRED_VARS.
CANDIDATE_VARS = [
    "PREC_ACC_NC",
    "PET",
    "T2",
    "PSFC",
    "NET_RADIATION",
    "MLCAPE",
    "WIND_2M",
    "VPD",
    "SNOW",
    "SMOIS_TOP_1M",
    "HGT",
    "NINO34_13week",
    "PDO_26week",
    "AMO_26week",
]

# Per-variable normalization methods
NORMALIZATION_METHODS = {
    "PREC_ACC_NC": "clim_anom",
    "PET": "clim_anom",
    "T2": "clim_anom",
    "PSFC": "clim_anom",
    "NET_RADIATION": "clim_anom",
    "MLCAPE": "clim_anom",
    "WIND_2M": "clim_anom",
    "VPD": "clim_anom",
    "SNOW": "clim_anom",
    "SMOIS_TOP_1M": "clim_anom",
    "SPEI3": "gridcell",
    "HGT": "global",
    "NINO34_13week": "global",
    "PDO_26week": "global",
    "AMO_26week": "global",
}

# Fixed hyperparameters
HPARAMS = {
    "nfet": 2000,
    "alpha": 0.9,
    "density": 0.3,
    "rho": 0.95,
    "ridge_alpha": 10000,
}

START_DATE = "1980-01-01"
N_ROLLOUT_WEEKS = 13
N_WARMUP_WEEKS = 104
K_KNN = 8
DEVICE = "cpu"

# This remains False because normalization is controlled per variable above.
USE_CLIM_ANOM = False
DEFAULT_NORMALIZATION = "gridcell"

# Important: do not reconstruct teacher-forced training predictions.
# This saves memory and returns rollout-only gt/predictions.
PREDICT_TRAIN_PERIOD = False


# ------------------------------------------------------------
# 2. Helper functions
# ------------------------------------------------------------

def load_end_dates(
    path: Path,
    region: str,
) -> list[str]:
    """
    Load end dates for one region.

    Expected columns:
      - region
      - end
    """
    df = pd.read_csv(path)
    df = df[df["region"] == region].copy()

    if df.empty:
        raise ValueError(f"No end dates found for region={region} in {path}")

    return pd.to_datetime(df["end"]).dt.strftime("%Y-%m-%d").tolist()


def generate_feature_combos(
    *,
    candidate_vars: list[str],
    required_vars: list[str],
    n_features_list: list[int],
) -> list[tuple[str, ...]]:
    """
    Generate all feature combinations of total size n_features
    that include required_vars.

    With:
      required_vars = ["SPEI3"]
      n_features_list = [3]

    this returns:
      SPEI3 + every possible pair of candidate predictors.
    """
    required_vars = list(dict.fromkeys(required_vars))
    candidate_pool = [v for v in candidate_vars if v not in required_vars]

    combos = []

    for n_features in n_features_list:
        n_extra = n_features - len(required_vars)

        if n_extra < 0:
            raise ValueError(
                f"n_features={n_features} is smaller than the number of "
                f"required variables={len(required_vars)}"
            )

        for extras in itertools.combinations(candidate_pool, n_extra):
            combo = tuple(required_vars + list(extras))
            combos.append(combo)

    return combos


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_predictor_names(
    combo: tuple[str, ...],
    required_vars: list[str],
) -> list[str]:
    """
    Return the non-required predictor variables from a feature combo.
    """
    required = set(required_vars)
    return [v for v in combo if v not in required]


# ------------------------------------------------------------
# 3. Main script
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the GRC feature-combination experiment."
    )
    parser.add_argument(
        "--region",
        choices=REGIONS,
        default=None,
        help="Run one region only. Default: run all five regions.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_SAVE_DIR,
        help="Directory for feature-combination CSV outputs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    regions = [args.region] if args.region is not None else REGIONS
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    feature_combos = generate_feature_combos(
        candidate_vars=CANDIDATE_VARS,
        required_vars=REQUIRED_VARS,
        n_features_list=N_FEATURES_LIST,
    )

    print(f"Generated {len(feature_combos)} feature combinations:")
    for combo in feature_combos:
        print("  ", combo)

    all_rows = []

    for region in regions:
        end_dates = load_end_dates(
            path=END_DATES_CSV,
            region=region,
        )

        print()
        print(f"Region: {region}")
        print(f"Number of end dates: {len(end_dates)}")

        for combo_idx, combo in enumerate(feature_combos, start=1):
            var_names = list(combo)
            combo_name = "__".join(var_names)
            predictors = get_predictor_names(combo, REQUIRED_VARS)

            combo_norm_methods = {
                var: NORMALIZATION_METHODS[var]
                for var in var_names
            }

            print()
            print("=" * 80)
            print(f"[{region}] Combo {combo_idx}/{len(feature_combos)}: {combo_name}")
            print("=" * 80)

            for end_date in end_dates:
                for seed in SEEDS:
                    print(
                        f"Running region={region} | end_date={end_date} | "
                        f"seed={seed} | vars={var_names}",
                        flush=True,
                    )

                    set_global_seed(seed)

                    cfg = ExperimentConfig(
                        region=region,
                        var_names=var_names,
                        start_date=START_DATE,
                        end_date=end_date,
                        nfet=HPARAMS["nfet"],
                        alpha=HPARAMS["alpha"],
                        density=HPARAMS["density"],
                        rho=HPARAMS["rho"],
                        ridge_alpha=HPARAMS["ridge_alpha"],

                        n_rollout_weeks=N_ROLLOUT_WEEKS,
                        n_warmup_weeks=N_WARMUP_WEEKS,
                        k_knn=K_KNN,
                        device=DEVICE,

                        normalization_methods=combo_norm_methods,
                        default_normalization=DEFAULT_NORMALIZATION,
                        use_clim_anom=USE_CLIM_ANOM,

                        ridge_n_sample_nodes=125,
                        ridge_sample_seed=0,
                        ridge_tol=1e-3,
                        ridge_max_iter=300,
                        ridge_lsqr_threshold_gb=1.0,

                        predict_train_period=False,
                    )

                    exp = Experiment(cfg)
                    gt_rollout, preds_rollout, metrics = exp.run()

                    if TARGET_VAR not in metrics.get("nrmse_by_var", {}):
                        raise KeyError(
                            f"TARGET_VAR={TARGET_VAR!r} not found in "
                            f"metrics['nrmse_by_var']. Available variables: "
                            f"{list(metrics.get('nrmse_by_var', {}).keys())}"
                        )

                    target_nrmse = float(metrics["nrmse_by_var"][TARGET_VAR])

                    print(
                        f"Target nRMSE | "
                        f"region={region} | "
                        f"end_date={end_date} | "
                        f"seed={seed} | "
                        f"combo={combo_name} | "
                        f"{TARGET_VAR}={target_nrmse:.4f}",
                        flush=True,
                    )

                    row = {
                        "region": region,
                        "end_date": end_date,
                        "seed": seed,
                        "combo_idx": combo_idx,
                        "combo_name": combo_name,
                        "n_features": len(var_names),
                        "target_var": TARGET_VAR,
                        "target_nrmse": target_nrmse,
                        "pooled_nrmse": float(metrics.get("nrmse", np.nan)),
                        "predictor_1": predictors[0] if len(predictors) > 0 else None,
                        "predictor_2": predictors[1] if len(predictors) > 1 else None,
                    }

                    # Save per-variable rollout nRMSE diagnostics too.
                    for var, value in metrics.get("nrmse_by_var", {}).items():
                        row[f"nrmse_{var}"] = float(value)

                    for hp_name, hp_val in HPARAMS.items():
                        row[hp_name] = hp_val

                    all_rows.append(row)

            # Save after each combo so progress is not lost.
            df_so_far = pd.DataFrame(all_rows)
            detail_path = save_dir / "feature_combo_target_nrmse_detail.csv"
            df_so_far.to_csv(detail_path, index=False)
            print(f"Saved progress to {detail_path}")

    # ------------------------------------------------------------
    # 4. Final outputs
    # ------------------------------------------------------------
    df_detail = pd.DataFrame(all_rows)

    detail_path = save_dir / "feature_combo_target_nrmse_detail.csv"
    df_detail.to_csv(detail_path, index=False)

    summary_cols = [
        "region",
        "combo_idx",
        "combo_name",
        "n_features",
        "target_var",
        "predictor_1",
        "predictor_2",
    ]

    df_summary = (
        df_detail
        .groupby(summary_cols, as_index=False, dropna=False)
        .agg(
            mean_target_nrmse=("target_nrmse", "mean"),
            std_target_nrmse=("target_nrmse", "std"),
            min_target_nrmse=("target_nrmse", "min"),
            max_target_nrmse=("target_nrmse", "max"),
            n_runs=("target_nrmse", "count"),
        )
    )

    # Rank feature combinations independently within each region.
    df_summary["rank"] = (
        df_summary
        .groupby("region")["mean_target_nrmse"]
        .rank(method="min", ascending=True)
        .astype(int)
    )

    df_summary = df_summary.sort_values(
        ["region", "rank", "mean_target_nrmse"],
        ascending=[True, True, True],
    )

    summary_path = save_dir / "feature_combo_target_nrmse_summary.csv"
    df_summary.to_csv(summary_path, index=False)

    # Optional predictor-level summary:
    # each predictor is credited with every combo in which it appears.
    predictor_rows = []

    for _, row in df_summary.iterrows():
        for predictor_col in ["predictor_1", "predictor_2"]:
            predictor = row[predictor_col]
            if pd.notna(predictor):
                predictor_rows.append(
                    {
                        "region": row["region"],
                        "predictor": predictor,
                        "combo_idx": row["combo_idx"],
                        "combo_name": row["combo_name"],
                        "mean_target_nrmse": row["mean_target_nrmse"],
                        "combo_rank": row["rank"],
                    }
                )

    df_predictor = pd.DataFrame(predictor_rows)

    if not df_predictor.empty:
        df_predictor_summary = (
            df_predictor
            .groupby(["region", "predictor"], as_index=False)
            .agg(
                mean_combo_target_nrmse=("mean_target_nrmse", "mean"),
                median_combo_target_nrmse=("mean_target_nrmse", "median"),
                best_combo_target_nrmse=("mean_target_nrmse", "min"),
                best_combo_rank=("combo_rank", "min"),
                n_combos=("combo_name", "count"),
            )
            .sort_values(
                ["region", "mean_combo_target_nrmse"],
                ascending=[True, True],
            )
        )

        predictor_summary_path = save_dir / "predictor_pair_participation_summary.csv"
        df_predictor_summary.to_csv(predictor_summary_path, index=False)
    else:
        predictor_summary_path = None

    print()
    print("Done.")
    print(f"Detail CSV: {detail_path}")
    print(f"Target summary CSV: {summary_path}")

    if predictor_summary_path is not None:
        print(f"Predictor participation summary CSV: {predictor_summary_path}")


if __name__ == "__main__":
    main()

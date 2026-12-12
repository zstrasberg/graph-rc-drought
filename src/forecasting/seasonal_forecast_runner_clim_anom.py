from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import torch
import yaml

from src.preprocessing.spei_calculator import run_forecast_from_preds
from src.hparam_opt.experiment_clim_anom import Experiment, ExperimentConfig
from src.paths import DATA_ROOT, processed_region_file

import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)


# ----------------------------
# Tensor / xarray helpers
# ----------------------------
def inverse_transform_tensor(
    tensor: torch.Tensor,
    *,
    dataset: Any,
    time_vals: np.ndarray,
) -> torch.Tensor:
    """
    Invert a normalized tensor of shape [1, T, N, V] back to raw units using
    the fitted per-variable transformer stored on the dataloader dataset.

    This supports the three normalization methods used by dataloaders_3options:
      - clim_anom
      - gridcell
      - global
    """
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError(f"Expected tensor shape [1, T, N, V], got {tuple(tensor.shape)}")

    arr = tensor.detach().cpu().numpy().astype(np.float32, copy=False)  # [1, T, N, V]
    _, T, N, V = arr.shape

    if len(time_vals) != T:
        raise ValueError(f"time_vals length {len(time_vals)} must match tensor T={T}.")
    if V != len(dataset.var_names):
        raise ValueError(f"tensor has V={V}, but dataset.var_names has {len(dataset.var_names)} variables.")

    out = np.empty_like(arr, dtype=np.float32)
    for j, var_name in enumerate(dataset.var_names):
        # dataset.inverse_transform_var expects [T, P]
        out[0, :, :, j] = dataset.inverse_transform_var(var_name, arr[0, :, :, j], time_vals)

    return torch.from_numpy(out).to(device=tensor.device, dtype=tensor.dtype)


def preds_tensor_to_xr(
    preds: torch.Tensor,
    *,
    region: str,
    var_names: list[str],
    time_vals: np.ndarray,
    template_path: str | Path | None = None,
    extra_vars: tuple[str, ...] = ("latitude", "longitude", "lat", "lon"),
) -> xr.Dataset:
    """
    Convert predictions with shape [1, T, N, V] into an xarray Dataset on the
    original y/x grid. time_vals are explicit because model targets are shifted
    one step relative to raw X inputs.
    """
    if preds.ndim != 4 or preds.shape[0] != 1:
        raise ValueError(f"Expected preds shape [1, T, N, V], got {tuple(preds.shape)}")

    _, T_pred, N, V = preds.shape
    if V != len(var_names):
        raise ValueError(f"preds have V={V}, but len(var_names)={len(var_names)}")
    if len(time_vals) != T_pred:
        raise ValueError(f"time_vals length {len(time_vals)} must match T_pred={T_pred}")

    if template_path is None:
        template_path = processed_region_file(region, eight_km=True)

    ds_template = xr.open_dataset(template_path)

    # Select only the requested output times for coordinates/extra vars.
    # This assumes the weekly timestamps exist in the template dataset.
    time_index = pd.DatetimeIndex(time_vals)
    ds_time = ds_template.sel(time=time_index)

    ny = ds_template.sizes["y"]
    nx = ds_template.sizes["x"]

    mask_da = ds_template[var_names[0]]
    if "time" in mask_da.dims:
        mask_2d = np.isfinite(mask_da.isel(time=0).values)
    else:
        mask_2d = np.isfinite(mask_da.values)

    n_valid = int(mask_2d.sum())
    if N != n_valid:
        raise ValueError(
            f"pred nodes N={N} but template valid-cell count={n_valid} "
            f"(full rectangle is {ny * nx} = {ny}*{nx})."
        )

    ds_pred = xr.Dataset(
        coords={
            "time": ds_time["time"],
            "y": ds_template["y"],
            "x": ds_template["x"],
        }
    )

    arr = preds[0].detach().cpu().numpy()  # [T_pred, N, V]
    for j, vname in enumerate(var_names):
        data_3d = np.full((T_pred, ny, nx), np.nan, dtype=arr.dtype)
        for t in range(T_pred):
            data_3d[t][mask_2d] = arr[t, :, j]

        ds_pred[vname] = xr.DataArray(
            data_3d,
            dims=("time", "y", "x"),
            coords=ds_pred.coords,
        )

    for name in extra_vars:
        if name in ds_pred:
            continue
        if name in ds_template.data_vars:
            da = ds_template[name]
        elif name in ds_template.coords:
            da = ds_template.coords[name]
        else:
            continue

        if "time" in da.dims:
            da = da.sel(time=ds_pred.time)

        ds_pred[name] = da

    return ds_pred


def add_forecast_coords(
    ds: xr.Dataset,
    *,
    forecast_start_date: str | np.datetime64,
    forecast_end_date: str | np.datetime64,
) -> xr.Dataset:
    ds = ds.assign_coords(
        forecast_start_date=np.datetime64(forecast_start_date),
        forecast_end_date=np.datetime64(forecast_end_date),
    )
    return ds.expand_dims("forecast_start_date")


# ----------------------------
# Config helpers
# ----------------------------
def load_cfg_constants(region: str, yaml_path: str | Path) -> dict[str, Any]:
    with open(yaml_path, "r") as f:
        cfg_yaml = yaml.safe_load(f)

    constants = cfg_yaml["constants"]
    region_hparams = cfg_yaml["regions"][region]

    cfg_constants = {
        "region": region,
        "var_names": constants["var_names"],
        "start_date": constants["start_date"],
        "nfet": region_hparams["nfet"],
        "alpha": region_hparams["alpha"],
        "density": region_hparams["density"],
        "rho": region_hparams["rho"],
        "ridge_alpha": region_hparams["ridge_alpha"],
        "n_rollout_weeks": constants["n_rollout_weeks"],
        "n_warmup_weeks": constants["n_warmup_weeks"],
        "k_knn": constants["k_knn"],
        "device": constants["device"],
        "normalization_methods": constants.get("normalization_methods", None),
        "default_normalization": constants.get("default_normalization", "gridcell"),
        "calculate_spei_from_predicted_p_pet": constants.get("calculate_spei_from_predicted_p_pet", False),
        "ridge_tol": constants.get("ridge_tol", 1e-3),
        "ridge_max_iter": constants.get("ridge_max_iter", 500),
        "ridge_lsqr_threshold_gb": constants.get("ridge_lsqr_threshold_gb", 25.0),
        "ridge_n_sample_nodes": constants.get("ridge_n_sample_nodes", None),
        "ridge_sample_seed": constants.get("ridge_sample_seed", 0),
        "predict_train_period": constants.get("predict_train_period", False),
        "use_clim_anom": constants.get("use_clim_anom", False),
    }

    return cfg_constants


# ----------------------------
# Date helpers
# ----------------------------
def _available_weekly_times(region: str) -> pd.DatetimeIndex:
    path = processed_region_file(region, eight_km=False)
    with xr.open_dataset(path) as ds:
        return pd.DatetimeIndex(ds["time"].values)


def generate_forecast_windows(
    *,
    region: str,
    start_year: int,
    end_year: int,
    forecast_start_month_days: list[str],
    n_rollout_weeks: int,
) -> list[dict[str, str]]:
    """
    For each requested calendar start date, choose the first available weekly
    timestep on/after that date as the rollout start. Then choose end_date as
    the final weekly timestep in the rollout window. This preserves the existing
    Experiment convention: end_date is the last date included in the dataset,
    and the final n_rollout_weeks are the autonomous forecast period.
    """
    times = _available_weekly_times(region)
    windows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for year in range(start_year, end_year + 1):
        for month_day in forecast_start_month_days:
            requested_start = pd.Timestamp(f"{year}-{month_day}")
            start_idx_arr = np.where(times >= requested_start)[0]
            if len(start_idx_arr) == 0:
                continue

            start_idx = int(start_idx_arr[0])
            end_idx = start_idx + int(n_rollout_weeks) - 1
            if end_idx >= len(times):
                # Not enough data for a complete rollout window.
                continue

            rollout_start = times[start_idx]
            end_date = times[end_idx]

            key = (rollout_start.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
            if key in seen:
                continue
            seen.add(key)

            windows.append(
                {
                    "requested_start_date": requested_start.strftime("%Y-%m-%d"),
                    "rollout_start_date": key[0],
                    "end_date": key[1],
                }
            )

    return windows


def concat_forecasts(ds_list: list[xr.Dataset]) -> xr.Dataset:
    if not ds_list:
        raise ValueError("No datasets to concatenate.")

    ds_out = xr.concat(ds_list, dim="forecast_start_date")
    return ds_out.sortby("forecast_start_date")


def _select_existing_vars(ds: xr.Dataset, names: list[str]) -> xr.Dataset:
    return ds[[v for v in names if v in ds.data_vars]]



# ----------------------------
# Resume / checkpoint helpers
# ----------------------------
VALID_RUN_MODES = {"all", "missing-only"}


def _prediction_paths(
    *,
    save_root: str | Path,
    region: str,
    seed: int,
    rollout_start_date: str,
    end_date: str,
) -> tuple[Path, Path]:
    """
    Return the two per-window checkpoint paths used to decide whether a
    forecast window is complete.
    """
    pred_dir = Path(save_root) / region / f"seed_{seed:03d}" / "preds"

    norm_path = (
        pred_dir
        / f"preds_{rollout_start_date}_{end_date}_norm.npz"
    )
    no_norm_path = (
        pred_dir
        / f"preds_{rollout_start_date}_{end_date}_no-norm.npz"
    )

    return norm_path, no_norm_path


def _window_checkpoint_complete(
    *,
    save_root: str | Path,
    region: str,
    seed: int,
    rollout_start_date: str,
    end_date: str,
) -> bool:
    """
    A forecast window is considered complete only if BOTH normalized and
    unnormalized NPZ prediction checkpoints exist and are non-empty.
    """
    norm_path, no_norm_path = _prediction_paths(
        save_root=save_root,
        region=region,
        seed=seed,
        rollout_start_date=rollout_start_date,
        end_date=end_date,
    )

    return (
        norm_path.is_file()
        and no_norm_path.is_file()
        and norm_path.stat().st_size > 0
        and no_norm_path.stat().st_size > 0
    )


def _load_saved_window(
    *,
    region: str,
    seed: int,
    rollout_start_date: str,
    end_date: str,
    cfg_constants: dict[str, Any],
    save_root: str | Path,
    n_jobs: int,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """
    Reconstruct one forecast window from its saved NPZ checkpoints.

    This lets missing-only mode skip the expensive Experiment run while still
    rebuilding the final combined forecasts_norm.nc, forecasts_no-norm.nc, and
    shared raw_norm.nc files from all completed windows.
    """
    norm_path, no_norm_path = _prediction_paths(
        save_root=save_root,
        region=region,
        seed=seed,
        rollout_start_date=rollout_start_date,
        end_date=end_date,
    )

    if not _window_checkpoint_complete(
        save_root=save_root,
        region=region,
        seed=seed,
        rollout_start_date=rollout_start_date,
        end_date=end_date,
    ):
        raise FileNotFoundError(
            "Cannot load incomplete forecast checkpoint pair:\n"
            f"  {norm_path}\n"
            f"  {no_norm_path}"
        )

    with np.load(norm_path, allow_pickle=True) as norm_npz:
        preds_norm_np = norm_npz["preds"].astype(np.float32, copy=False)
        gt_norm_np = norm_npz["gt"].astype(np.float32, copy=False)
        target_time_vals = norm_npz["time"].astype("datetime64[ns]")
        rollout_time_vals = norm_npz["rollout_time"].astype("datetime64[ns]")
        var_names = [str(v) for v in norm_npz["var_names"].tolist()]

    with np.load(no_norm_path, allow_pickle=True) as no_norm_npz:
        preds_no_norm_np = no_norm_npz["preds"].astype(
            np.float32,
            copy=False,
        )
        no_norm_time_vals = no_norm_npz["time"].astype("datetime64[ns]")
        no_norm_rollout_time_vals = no_norm_npz["rollout_time"].astype(
            "datetime64[ns]"
        )
        no_norm_var_names = [
            str(v) for v in no_norm_npz["var_names"].tolist()
        ]

    if var_names != no_norm_var_names:
        raise ValueError(
            f"[{region}] seed={seed} checkpoint variable mismatch for "
            f"{rollout_start_date} to {end_date}."
        )

    if not np.array_equal(target_time_vals, no_norm_time_vals):
        raise ValueError(
            f"[{region}] seed={seed} checkpoint time mismatch for "
            f"{rollout_start_date} to {end_date}."
        )

    if not np.array_equal(
        rollout_time_vals,
        no_norm_rollout_time_vals,
    ):
        raise ValueError(
            f"[{region}] seed={seed} checkpoint rollout-time mismatch for "
            f"{rollout_start_date} to {end_date}."
        )

    preds_norm = torch.from_numpy(preds_norm_np)
    gt_norm = torch.from_numpy(gt_norm_np)
    preds_no_norm = torch.from_numpy(preds_no_norm_np)

    ds_preds_norm_full = preds_tensor_to_xr(
        preds_norm,
        region=region,
        var_names=var_names,
        time_vals=target_time_vals,
    )
    ds_raw_norm_full = preds_tensor_to_xr(
        gt_norm,
        region=region,
        var_names=var_names,
        time_vals=target_time_vals,
    )
    ds_preds_no_norm_full = preds_tensor_to_xr(
        preds_no_norm,
        region=region,
        var_names=var_names,
        time_vals=target_time_vals,
    )

    ds_fcst_norm = ds_preds_norm_full.sel(time=rollout_time_vals)
    ds_raw_norm = ds_raw_norm_full.sel(time=rollout_time_vals)
    ds_fcst_no_norm = ds_preds_no_norm_full.sel(
        time=rollout_time_vals
    )

    # Preserve the same optional SPEI/SPI postprocessing behavior as a newly
    # generated forecast, using the saved raw-unit prediction array.
    if cfg_constants.get(
        "calculate_spei_from_predicted_p_pet",
        False,
    ):
        ds_gt = xr.open_dataset(processed_region_file(region, eight_km=True))
        try:
            calibs_path = (
                DATA_ROOT / "regions" / region / "processed"
                / f"{region}_weekly_19791007_20241006_8km_spi_spei_calibs_ts13_W.joblib"
            )

            ds_calc = run_forecast_from_preds(
                ds_gt=ds_gt,
                ds_preds=ds_preds_no_norm_full,
                calibs_path=calibs_path,
                n_rollout_weeks=cfg_constants["n_rollout_weeks"],
                timescale=13,
                n_jobs=n_jobs,
                return_rollout_only=True,
            )
        finally:
            ds_gt.close()

        no_norm_vars = list(
            dict.fromkeys(var_names + ["SPI3", "SPEI3"])
        )
        ds_fcst_no_norm = _select_existing_vars(
            ds_calc,
            no_norm_vars,
        )

    forecast_end_date = pd.to_datetime(
        rollout_time_vals[-1]
    ).strftime("%Y-%m-%d")

    ds_fcst_norm = add_forecast_coords(
        ds_fcst_norm,
        forecast_start_date=rollout_start_date,
        forecast_end_date=forecast_end_date,
    )
    ds_raw_norm = add_forecast_coords(
        ds_raw_norm,
        forecast_start_date=rollout_start_date,
        forecast_end_date=forecast_end_date,
    )
    ds_fcst_no_norm = add_forecast_coords(
        ds_fcst_no_norm,
        forecast_start_date=rollout_start_date,
        forecast_end_date=forecast_end_date,
    )

    return ds_fcst_norm, ds_fcst_no_norm, ds_raw_norm


# ----------------------------
# One forecast run
# ----------------------------
def run_one_end_date(
    *,
    region: str,
    end_date: str,
    seed: int,
    cfg_constants: dict[str, Any],
    save_root: str | Path,
    n_jobs: int = 32,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    # Match the seed-setting behavior used in hyperparameter optimization.
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = ExperimentConfig(
        region=cfg_constants["region"],
        var_names=cfg_constants["var_names"],
        start_date=cfg_constants["start_date"],
        end_date=end_date,
        nfet=cfg_constants["nfet"],
        alpha=cfg_constants["alpha"],
        density=cfg_constants["density"],
        rho=cfg_constants["rho"],
        ridge_alpha=cfg_constants["ridge_alpha"],
        n_rollout_weeks=cfg_constants["n_rollout_weeks"],
        n_warmup_weeks=cfg_constants["n_warmup_weeks"],
        k_knn=cfg_constants["k_knn"],
        device=cfg_constants["device"],
        use_clim_anom=cfg_constants.get("use_clim_anom", False),

        ridge_tol=cfg_constants.get("ridge_tol", 1e-3),
        ridge_max_iter=cfg_constants.get("ridge_max_iter", 500),
        ridge_lsqr_threshold_gb=cfg_constants.get("ridge_lsqr_threshold_gb", 25.0),

        ridge_n_sample_nodes=cfg_constants.get("ridge_n_sample_nodes", None),
        ridge_sample_seed=cfg_constants.get("ridge_sample_seed", 0),

        predict_train_period=cfg_constants.get("predict_train_period", False),
        normalization_methods=cfg_constants.get("normalization_methods", None),
        default_normalization=cfg_constants.get("default_normalization", "gridcell"),
    )

    exp = Experiment(cfg)
    gt_norm, full_preds_norm, metrics = exp.run()

    print(f"[{region}] seed={seed} | end_date={end_date} | metrics: {metrics}")

    dataset = exp.ds
    var_names = dataset.var_names

    # full_preds and gt are aligned with outp, so their timestamps are target times:
    # raw dataset times shifted by one, then sliced after warmup.
    T_pred = full_preds_norm.shape[1]

    if cfg.predict_train_period:
        # Returned tensors contain teacher-forced training predictions
        # followed by the autonomous rollout.
        target_time_vals = dataset.time_vals[1:][
            cfg.n_warmup_weeks : cfg.n_warmup_weeks + T_pred
        ]
        rollout_time_vals = target_time_vals[-cfg.n_rollout_weeks:]

    else:
        # Returned tensors are rollout-only and correspond to the final
        # n_rollout_weeks target timestamps in this experiment.
        rollout_time_vals = dataset.time_vals[1:][-cfg.n_rollout_weeks:]
        target_time_vals = rollout_time_vals
        
    rollout_time_vals = target_time_vals[-cfg.n_rollout_weeks:]

    full_preds_no_norm = inverse_transform_tensor(
        full_preds_norm,
        dataset=dataset,
        time_vals=target_time_vals,
    )
    gt_no_norm = inverse_transform_tensor(
        gt_norm,
        dataset=dataset,
        time_vals=target_time_vals,
    )

    # --------------------------------------------------
    # Save normalized and unnormalized prediction arrays
    # --------------------------------------------------
    pred_dir = Path(save_root) / region / f"seed_{seed:03d}" / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    rollout_start_date = pd.to_datetime(rollout_time_vals[0]).strftime("%Y-%m-%d")
    forecast_end_date = pd.to_datetime(rollout_time_vals[-1]).strftime("%Y-%m-%d")

    pred_path_norm = pred_dir / f"preds_{rollout_start_date}_{end_date}_norm.npz"
    pred_path_no_norm = pred_dir / f"preds_{rollout_start_date}_{end_date}_no-norm.npz"

    np.savez_compressed(
        pred_path_norm,
        preds=full_preds_norm.detach().cpu().numpy(),
        gt=gt_norm.detach().cpu().numpy(),
        time=target_time_vals.astype("datetime64[ns]"),
        rollout_time=rollout_time_vals.astype("datetime64[ns]"),
        var_names=np.array(var_names, dtype=object),
        n_rollout_weeks=np.array(cfg.n_rollout_weeks),
        normalization_methods=np.array(
            [cfg.normalization_methods.get(v, cfg.default_normalization) if cfg.normalization_methods else cfg.default_normalization for v in var_names],
            dtype=object,
        ),
    )

    np.savez_compressed(
        pred_path_no_norm,
        preds=full_preds_no_norm.detach().cpu().numpy(),
        gt=gt_no_norm.detach().cpu().numpy(),
        time=target_time_vals.astype("datetime64[ns]"),
        rollout_time=rollout_time_vals.astype("datetime64[ns]"),
        var_names=np.array(var_names, dtype=object),
        n_rollout_weeks=np.array(cfg.n_rollout_weeks),
        normalization_methods=np.array(
            [cfg.normalization_methods.get(v, cfg.default_normalization) if cfg.normalization_methods else cfg.default_normalization for v in var_names],
            dtype=object,
        ),
    )

    print(f"[{region}] saved: {pred_path_norm}")
    print(f"[{region}] saved: {pred_path_no_norm}")

    # --------------------------------------------------
    # Convert full predictions to xarray, then keep rollout only for forecasts.nc
    # --------------------------------------------------
    ds_preds_norm_full = preds_tensor_to_xr(
        full_preds_norm,
        region=cfg.region,
        var_names=cfg.var_names,
        time_vals=target_time_vals,
    )
    
    ds_raw_norm_full = preds_tensor_to_xr(
        gt_norm,
        region=cfg.region,
        var_names=cfg.var_names,
        time_vals=target_time_vals,
    )
    
    ds_preds_no_norm_full = preds_tensor_to_xr(
        full_preds_no_norm,
        region=cfg.region,
        var_names=cfg.var_names,
        time_vals=target_time_vals,
    )

    ds_fcst_norm = ds_preds_norm_full.sel(time=rollout_time_vals)
    ds_raw_norm = ds_raw_norm_full.sel(time=rollout_time_vals)
    ds_fcst_no_norm = ds_preds_no_norm_full.sel(time=rollout_time_vals)

    # Optionally calculate SPI3/SPEI3 from predicted P/PET in raw units.
    # Default is False. If False, SPEI3 is saved only if it is modeled and
    # therefore appears in cfg.var_names.
    if cfg_constants.get("calculate_spei_from_predicted_p_pet", False):
        ds_gt = xr.open_dataset(processed_region_file(cfg.region, eight_km=True))
        calibs_path = (
            DATA_ROOT / "regions" / cfg.region / "processed"
            / f"{cfg.region}_weekly_19791007_20241006_8km_spi_spei_calibs_ts13_W.joblib"
        )

        ds_calc = run_forecast_from_preds(
            ds_gt=ds_gt,
            ds_preds=ds_preds_no_norm_full,
            calibs_path=calibs_path,
            n_rollout_weeks=cfg.n_rollout_weeks,
            timescale=13,
            n_jobs=n_jobs,
            return_rollout_only=True,
        )

        # Keep modeled vars plus calculated SPI3/SPEI3 if available.
        no_norm_vars = list(dict.fromkeys(cfg.var_names + ["SPI3", "SPEI3"]))
        ds_fcst_no_norm = _select_existing_vars(ds_calc, no_norm_vars)

    ds_fcst_norm = add_forecast_coords(
        ds_fcst_norm,
        forecast_start_date=rollout_start_date,
        forecast_end_date=forecast_end_date,
    )
    
    ds_raw_norm = add_forecast_coords(
        ds_raw_norm,
        forecast_start_date=rollout_start_date,
        forecast_end_date=forecast_end_date,
    )
        
    ds_fcst_no_norm = add_forecast_coords(
        ds_fcst_no_norm,
        forecast_start_date=rollout_start_date,
        forecast_end_date=forecast_end_date,
    )

    return ds_fcst_norm, ds_fcst_no_norm, ds_raw_norm


# ----------------------------
# Main public runner
# ----------------------------
def run(
    *,
    regions: list[str],
    start_year: int,
    end_year: int,
    save_root: str | Path,
    seeds: list[int],
    yaml_path: str | Path = "src/configs/grc_forecast_config_clim_anom.yaml",
    n_jobs: int = 32,
    mode: str = "all",
) -> None:
    """
    Runs forecasts for all specified regions and forecast windows, then saves:
      - forecasts_norm.nc
      - forecasts_no-norm.nc

    Forecast windows are controlled by constants.forecast_start_month_days in YAML.
    Each requested date is mapped to the first weekly timestep on/after that date.

    Modes
    -----
    all
        Run every requested forecast window, overwriting existing NPZ
        checkpoints.

    missing-only
        Treat a window as complete when both its normalized and unnormalized
        NPZ checkpoints exist. Skip those expensive Experiment runs, run only
        missing/incomplete windows, then rebuild the combined NetCDF files
        from all checkpoint files.
    """
    if mode not in VALID_RUN_MODES:
        raise ValueError(
            f"mode must be one of {sorted(VALID_RUN_MODES)}, got {mode!r}"
        )

    with open(yaml_path, "r") as f:
        cfg_yaml = yaml.safe_load(f)

    constants = cfg_yaml["constants"]
    forecast_start_month_days = constants.get(
        "forecast_start_month_days",
        ["01-01", "04-01", "07-01", "10-01"],
    )

    for region in regions:
        print(f"\n===== Running region: {region} =====")

        cfg_constants = load_cfg_constants(region=region, yaml_path=yaml_path)
        forecast_windows = generate_forecast_windows(
            region=region,
            start_year=start_year,
            end_year=end_year,
            forecast_start_month_days=forecast_start_month_days,
            n_rollout_weeks=cfg_constants["n_rollout_weeks"],
        )

        print(f"[{region}] generated {len(forecast_windows)} forecast windows")

        if not seeds:
            raise ValueError("seeds must be a non-empty list of integers.")

        region_out_dir = Path(save_root) / region
        region_out_dir.mkdir(parents=True, exist_ok=True)

        # Ground truth is identical across seeds. Save it once using the
        # first seed's returned ground-truth datasets.
        all_raw_norm: list[xr.Dataset] = []

        for seed_index, seed in enumerate(seeds):
            print(f"\n===== Running region: {region} | seed: {seed} =====")

            all_fcsts_norm: list[xr.Dataset] = []
            all_fcsts_no_norm: list[xr.Dataset] = []

            n_skipped = 0
            n_run = 0

            for window in forecast_windows:
                rollout_start_date = window["rollout_start_date"]
                end_date = window["end_date"]

                checkpoint_complete = _window_checkpoint_complete(
                    save_root=save_root,
                    region=region,
                    seed=seed,
                    rollout_start_date=rollout_start_date,
                    end_date=end_date,
                )

                if mode == "missing-only" and checkpoint_complete:
                    print(
                        f"[{region}] seed={seed} | "
                        f"SKIP existing | rollout_start={rollout_start_date} | "
                        f"end_date={end_date}",
                        flush=True,
                    )

                    ds_fcst_norm, ds_fcst_no_norm, ds_raw_norm = (
                        _load_saved_window(
                            region=region,
                            seed=seed,
                            rollout_start_date=rollout_start_date,
                            end_date=end_date,
                            cfg_constants=cfg_constants,
                            save_root=save_root,
                            n_jobs=n_jobs,
                        )
                    )
                    n_skipped += 1

                else:
                    if mode == "missing-only":
                        status = "RUN missing/incomplete"
                    else:
                        status = "RUN"

                    print(
                        f"[{region}] seed={seed} | {status} | "
                        f"requested_start={window['requested_start_date']} | "
                        f"rollout_start={rollout_start_date} | "
                        f"end_date={end_date}",
                        flush=True,
                    )

                    ds_fcst_norm, ds_fcst_no_norm, ds_raw_norm = (
                        run_one_end_date(
                            region=region,
                            end_date=end_date,
                            seed=seed,
                            cfg_constants=cfg_constants,
                            save_root=save_root,
                            n_jobs=n_jobs,
                        )
                    )
                    n_run += 1

                all_fcsts_norm.append(ds_fcst_norm)
                all_fcsts_no_norm.append(ds_fcst_no_norm)

                if seed_index == 0:
                    all_raw_norm.append(ds_raw_norm)

            print(
                f"[{region}] seed={seed} checkpoint summary: "
                f"{n_skipped} skipped, {n_run} run, "
                f"{len(forecast_windows)} total"
            )

            ds_all_norm = concat_forecasts(all_fcsts_norm)
            ds_all_no_norm = concat_forecasts(all_fcsts_no_norm)

            seed_out_dir = region_out_dir / f"seed_{seed:03d}"
            seed_out_dir.mkdir(parents=True, exist_ok=True)

            forecast_path_norm = seed_out_dir / "forecasts_norm.nc"
            forecast_path_no_norm = seed_out_dir / "forecasts_no-norm.nc"

            ds_all_norm.to_netcdf(forecast_path_norm)
            ds_all_no_norm.to_netcdf(forecast_path_no_norm)

            print(f"[{region}] seed={seed} saved: {forecast_path_norm}")
            print(f"[{region}] seed={seed} saved: {forecast_path_no_norm}")

        ds_all_raw_norm = concat_forecasts(all_raw_norm)
        forecast_path_raw_norm = region_out_dir / "raw_norm.nc"
        ds_all_raw_norm.to_netcdf(forecast_path_raw_norm)

        print(f"[{region}] saved shared ground truth: {forecast_path_raw_norm}")

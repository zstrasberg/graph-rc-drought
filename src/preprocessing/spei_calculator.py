from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.paths import DATA_ROOT
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed, dump, load
from scipy.stats import fisk, gamma
from spei.si import SI


# -----------------------------
# Calibration dataclass
# -----------------------------
@dataclass
class StdIndexCalibration:
    """Picklable calibration needed to compute a standardized index later."""
    dist_dict: dict
    timescale: int
    fit_freq: str | None
    dist_name: str
    prob_zero: bool = False


# -----------------------------
# Fit helpers
# -----------------------------
def fit_calibration_one_point(
    series_train: pd.Series,
    *,
    dist,                   # scipy.stats distribution object
    dist_name: str,
    timescale: int = 13,
    fit_freq: str | None = "ME",
    prob_zero: bool = False,
) -> StdIndexCalibration:
    series_train = series_train.astype(float)
    series_train = series_train.interpolate(method="time", limit_direction="both")

    si_obj = SI(
        series=series_train,
        dist=dist,
        timescale=timescale,
        fit_freq=fit_freq,
        fit_window=0,
        fit_method="MLE",
        prob_zero=prob_zero,
    )
    si_obj.fit_distribution()
    dist_dict = si_obj._dist_dict  # private but required for injection

    return StdIndexCalibration(
        dist_dict=dist_dict,
        timescale=timescale,
        fit_freq=fit_freq,
        dist_name=dist_name,
        prob_zero=prob_zero,
    )


def _predict_from_calibration(
    calib: StdIndexCalibration,
    series_full: pd.Series,
    *,
    dist,
    warmup_series: pd.Series | None = None,
) -> pd.Series:
    series_full = series_full.astype(float)

    if warmup_series is not None:
        need = calib.timescale - 1
        if need > 0:
            series_full = pd.concat([warmup_series.iloc[-need:], series_full])

    series_full = series_full.loc[~series_full.index.duplicated(keep="last")].sort_index()
    series_full = series_full.interpolate(method="time", limit_direction="both")

    si_obj = SI(
        series=series_full,
        dist=dist,
        timescale=calib.timescale,
        fit_freq=calib.fit_freq,
        fit_window=0,
        fit_method="MLE",
        prob_zero=calib.prob_zero,
    )
    si_obj._dist_dict = calib.dist_dict  # inject fitted params

    out = si_obj.predict(series_full)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


# -----------------------------
# Per-point wrappers for SPEI + SPI
# -----------------------------
def fit_spei_spi_calibration_one_point(
    prec_train: pd.Series,
    pet_train: pd.Series,
    *,
    timescale: int = 13,
    fit_freq: str | None = "ME",
) -> tuple[StdIndexCalibration, StdIndexCalibration]:
    # align
    prec_train, pet_train = prec_train.align(pet_train, join="inner")

    # SPEI uses D = P - PET with fisk (log-logistic)
    D_train = (prec_train - pet_train)
    spei_calib = fit_calibration_one_point(
        D_train,
        dist=fisk,
        dist_name="fisk",
        timescale=timescale,
        fit_freq=fit_freq,
        prob_zero=False,
    )

    # SPI uses P only with gamma (common)
    spi_calib = fit_calibration_one_point(
        prec_train,
        dist=gamma,
        dist_name="gamma",
        timescale=timescale,
        fit_freq=fit_freq,
        prob_zero=False,
    )

    return spei_calib, spi_calib


def spei_spi_from_calibration_one_point(
    spei_calib: StdIndexCalibration,
    spi_calib: StdIndexCalibration,
    prec_full: pd.Series,
    pet_full: pd.Series,
    *,
    warmup_prec: pd.Series | None = None,
    warmup_pet: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    # align
    prec_full, pet_full = prec_full.align(pet_full, join="inner")

    # --- SPEI ---
    D_full = (prec_full - pet_full)
    warmup_D = None
    if warmup_prec is not None and warmup_pet is not None:
        wp, we = warmup_prec.align(warmup_pet, join="inner")
        warmup_D = (wp - we)

    spei_series = _predict_from_calibration(
        spei_calib,
        D_full,
        dist=fisk,
        warmup_series=warmup_D,
    )

    # Reindex back to the original time support (no warmup prefix)
    spei_series = spei_series.reindex(prec_full.index).interpolate(method="time", limit_direction="both")

    # --- SPI ---
    spi_series = _predict_from_calibration(
        spi_calib,
        prec_full,
        dist=gamma,
        warmup_series=warmup_prec,
    )
    spi_series = spi_series.reindex(prec_full.index).interpolate(method="time", limit_direction="both")

    return spei_series, spi_series


# -----------------------------
# Wide extraction
# -----------------------------
def _to_wide_arrays(
    ds: xr.Dataset,
    *,
    prec_name: str = "PREC_ACC_NC",
    pet_name: str = "PET",
    time_dim: str = "time",
    y_dim: str = "y",
    x_dim: str = "x",
) -> tuple[pd.DatetimeIndex, pd.MultiIndex, np.ndarray, np.ndarray]:
    df = ds[[prec_name, pet_name]].to_dataframe().dropna()

    wide = (
        df.reset_index()
          .pivot_table(index=time_dim, columns=[y_dim, x_dim], values=[prec_name, pet_name])
          .sort_index()
    )

    time_index = pd.DatetimeIndex(wide.index)
    pt_index = wide[prec_name].columns

    P_wide = wide[prec_name].to_numpy(dtype=np.float64, copy=False)
    PET_wide = wide[pet_name].to_numpy(dtype=np.float64, copy=False)

    return time_index, pt_index, P_wide, PET_wide


# -----------------------------
# Regrid wide back to ds structure
# -----------------------------
def wide_to_dataarray(
    W: np.ndarray,                 # [T, N]
    *,
    ds_template: xr.Dataset,
    time_index: pd.DatetimeIndex,
    pt_index: pd.MultiIndex,       # (y,x), len N
    time_dim: str = "time",
    y_dim: str = "y",
    x_dim: str = "x",
    name: str,
) -> xr.DataArray:
    y_vals = ds_template[y_dim].values
    x_vals = ds_template[x_dim].values

    out = xr.DataArray(
        np.full((len(time_index), len(y_vals), len(x_vals)), np.nan, dtype=np.float32),
        dims=(time_dim, y_dim, x_dim),
        coords={time_dim: time_index, y_dim: y_vals, x_dim: x_vals},
        name=name,
    )

    y_to_i = {v: i for i, v in enumerate(y_vals)}
    x_to_j = {v: j for j, v in enumerate(x_vals)}

    for col, (y, x) in enumerate(pt_index.to_list()):
        if y in y_to_i and x in x_to_j:
            out[:, y_to_i[y], x_to_j[x]] = W[:, col]

    return out


# -----------------------------
# joblib point functions
# -----------------------------
def _fit_calib_point(
    j: int,
    *,
    time_index: pd.DatetimeIndex,
    P_wide: np.ndarray,
    PET_wide: np.ndarray,
    train_idx: np.ndarray,
    timescale: int,
    fit_freq: str | None,
) -> tuple[StdIndexCalibration, StdIndexCalibration]:
    prec_full = pd.Series(P_wide[:, j], index=time_index)
    pet_full  = pd.Series(PET_wide[:, j], index=time_index)

    prec_train = prec_full.iloc[train_idx]
    pet_train  = pet_full.iloc[train_idx]

    return fit_spei_spi_calibration_one_point(
        prec_train,
        pet_train,
        timescale=timescale,
        fit_freq=fit_freq,
    )


def _apply_point(
    j: int,
    *,
    calibs: tuple[StdIndexCalibration, StdIndexCalibration],
    time_index: pd.DatetimeIndex,
    P_wide: np.ndarray,
    PET_wide: np.ndarray,
    train_idx: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    spei_calib, spi_calib = calibs

    prec_full = pd.Series(P_wide[:, j], index=time_index)
    pet_full  = pd.Series(PET_wide[:, j], index=time_index)

    warmup_prec = warmup_pet = None
    if train_idx is not None:
        warmup_prec = prec_full.iloc[train_idx]
        warmup_pet  = pet_full.iloc[train_idx]

    spei, spi = spei_spi_from_calibration_one_point(
        spei_calib,
        spi_calib,
        prec_full,
        pet_full,
        warmup_prec=warmup_prec,
        warmup_pet=warmup_pet,
    )

    return (
        spei.to_numpy(dtype=np.float32, copy=False),
        spi.to_numpy(dtype=np.float32, copy=False),
    )


# -----------------------------
# Main runner
# -----------------------------
def run(
    *,
    region: str,
    base_dir: str | Path = DATA_ROOT / "regions",
    in_subdir: str = "processed",
    in_suffix: str = "_weekly_19791007_20241006_8km.nc", # Updated to match new files
    prec_name: str = "PREC_ACC_NC",
    pet_name: str = "PET",
    timescale: int = 13,           # <-- SPI-3 / SPEI-3 for weekly ~= 13 weeks
    fit_freq: str | None = "ME",   # <-- keep month-end fitting
    train_end: str = "2010-01-01",
    n_jobs: int = 32,
    calibs_path: str | Path | None = None,
    recompute_calibs: bool = False,
) -> Path:
    """
    Loads region dataset, computes SPEI-3 and SPI-3 from PREC/PET, and
    OVERWRITES the input NetCDF safely (write temp then replace).
    """
    base_dir = Path(base_dir)
    in_path = base_dir / region / in_subdir / f"{region}{in_suffix}"
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    ds = xr.open_dataset(in_path)

    time_index, pt_index, P_wide, PET_wide = _to_wide_arrays(
        ds, prec_name=prec_name, pet_name=pet_name
    )

    train_end_ts = pd.Timestamp(train_end)
    train_idx = np.where(time_index < train_end_ts)[0]

    if calibs_path is None:
        calibs_path = in_path.with_suffix("").as_posix() + f"_spi_spei_calibs_ts{timescale}_{fit_freq}.joblib"
    calibs_path = Path(calibs_path)

    if recompute_calibs or (not calibs_path.exists()):
        calibs = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(_fit_calib_point)(
                j,
                time_index=time_index,
                P_wide=P_wide,
                PET_wide=PET_wide,
                train_idx=train_idx,
                timescale=timescale,
                fit_freq=fit_freq,
            )
            for j in range(P_wide.shape[1])
        )
        dump(calibs, calibs_path)
    else:
        calibs = load(calibs_path)

    # Apply
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_apply_point)(
            j,
            calibs=calibs[j],
            time_index=time_index,
            P_wide=P_wide,
            PET_wide=PET_wide,
            train_idx=train_idx,
        )
        for j in range(P_wide.shape[1])
    )

    spei_cols = [r[0] for r in results]  # list of [T]
    spi_cols  = [r[1] for r in results]

    SPEI_wide = np.column_stack(spei_cols)  # [T, N]
    SPI_wide  = np.column_stack(spi_cols)   # [T, N]

    spei_da = wide_to_dataarray(
        SPEI_wide,
        ds_template=ds,
        time_index=time_index,
        pt_index=pt_index,
        name="SPEI3",
    )
    spi_da = wide_to_dataarray(
        SPI_wide,
        ds_template=ds,
        time_index=time_index,
        pt_index=pt_index,
        name="SPI3",
    )

    ds_out = ds.copy()
    ds_out["SPEI3"] = spei_da
    ds_out["SPI3"] = spi_da

    # write temp then replace original
    tmp_path = in_path.with_suffix(in_path.suffix + ".tmp")
    encoding = {var: {"zlib": True, "complevel": 4} for var in ds_out.data_vars}

    ds.close()
    ds_out.to_netcdf(tmp_path, encoding=encoding)
    ds_out.close()

    tmp_path.replace(in_path)
    return in_path


def build_ds_spei_hybrid_by_time(
    *,
    ds_gt: xr.Dataset,
    ds_preds: xr.Dataset,
    n_rollout_weeks: int,
    timescale: int = 13,
    prec_name: str = "PREC_ACC_NC",
    pet_name: str = "PET",
    include_full_history: bool = True,   # NEW
) -> xr.Dataset:
    preds_roll = ds_preds.isel(time=slice(-n_rollout_weeks, None))
    roll_times = pd.DatetimeIndex(preds_roll.time.values)
    start_time = roll_times[0]

    gt_times = pd.DatetimeIndex(ds_gt.time.values)
    matches = np.where(gt_times == start_time)[0]
    if len(matches) == 0:
        raise ValueError(f"Pred rollout start_time {start_time} not found in ds_gt.time.")
    i0 = int(matches[0])

    if include_full_history:
        gt_part = ds_gt.isel(time=slice(0, i0))
    else:
        need = timescale - 1
        gt_part = ds_gt.isel(time=slice(i0 - need, i0))

    ds_spei = xr.concat([gt_part, preds_roll], dim="time")
    t = pd.DatetimeIndex(ds_spei.time.values)
    keep = ~t.duplicated(keep="last")
    return ds_spei.isel(time=np.where(keep)[0]).sortby("time")

def run_forecast_from_preds(
    *,
    ds_gt: xr.Dataset,
    ds_preds: xr.Dataset,
    calibs_path: str | Path,
    n_rollout_weeks: int = 26,
    timescale: int = 13,
    prec_name: str = "PREC_ACC_NC",
    pet_name: str = "PET",
    n_jobs: int = 32,
    return_rollout_only: bool = True,
) -> xr.Dataset:
    """
    Uses your existing wide + apply pipeline with a hybrid ds_spei
    built from: GT warmup tail + preds rollout.

    Returns:
      - If return_rollout_only=True: SPEI3/SPI3 only on rollout timestamps (from ds_preds)
      - Else: SPEI3/SPI3 on [warmup tail + rollout] time range
    """
    calibs_path = Path(calibs_path)
    if not calibs_path.exists():
        raise FileNotFoundError(calibs_path)

    # 1) Build hybrid dataset in the exact format _to_wide_arrays expects
    ds_spei = build_ds_spei_hybrid_by_time(
        ds_gt=ds_gt,
        ds_preds=ds_preds,
        n_rollout_weeks=n_rollout_weeks,
        timescale=timescale,
        prec_name=prec_name,
        pet_name=pet_name,
        include_full_history=True,   # include full GT history for better warmup stats (since we have it here
    )

    # 2) Convert to wide arrays (reuses your function)
    time_index, pt_index, P_wide, PET_wide = _to_wide_arrays(
        ds_spei, prec_name=prec_name, pet_name=pet_name
    )

    # 3) Load calibrations fit on TRAIN ONLY
    calibs = load(calibs_path)

    N = P_wide.shape[1]
    if len(calibs) != N:
        raise ValueError(f"Calibration length {len(calibs)} != number of points {N}")

    # 4) Apply calibs across full hybrid series
    # IMPORTANT: train_idx=None because ds_spei already includes the warmup history
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_apply_point)(
            j,
            calibs=calibs[j],
            time_index=time_index,
            P_wide=P_wide,
            PET_wide=PET_wide,
            train_idx=None,
        )
        for j in range(N)
    )

    SPEI_wide = np.column_stack([r[0] for r in results]).astype(np.float32, copy=False)
    SPI_wide  = np.column_stack([r[1] for r in results]).astype(np.float32, copy=False)

    spei_da = wide_to_dataarray(
        SPEI_wide,
        ds_template=ds_spei,
        time_index=time_index,
        pt_index=pt_index,
        name="SPEI3",
    )
    spi_da = wide_to_dataarray(
        SPI_wide,
        ds_template=ds_spei,
        time_index=time_index,
        pt_index=pt_index,
        name="SPI3",
    )

    ds_out = ds_spei.copy()
    ds_out["SPEI3"] = spei_da
    ds_out["SPI3"] = spi_da

    if return_rollout_only:
        # rollout timestamps are the last n_rollout_weeks times in ds_preds
        roll_times = ds_preds.time.values[-n_rollout_weeks:]
        ds_out = ds_out.sel(time=roll_times)

    return ds_out




if __name__ == "__main__":
    path = run(region="central_ca")
    print(f"Overwrote: {path}")
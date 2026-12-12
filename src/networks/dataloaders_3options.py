from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import lightning as pl
import xarray as xr

from src.paths import DATA_ROOT
from sklearn.preprocessing import StandardScaler


VALID_NORMALIZATION_METHODS = {"clim_anom", "gridcell", "global"}


def _ensure_time_yx(da: xr.DataArray, time: xr.DataArray) -> xr.DataArray:
    if "time" not in da.dims:
        da = da.expand_dims(time=time).transpose("time", "y", "x")
    else:
        da = da.transpose("time", "y", "x")
    return da


def _get_week_index(time_values: np.ndarray) -> np.ndarray:
    """
    Return ISO week number (1..53) for each timestamp.
    """
    return pd.DatetimeIndex(time_values).isocalendar().week.to_numpy().astype(np.int16)


@dataclass
class VarTransformParams:
    scaler: StandardScaler
    normalization_method: str
    clim_mean: Optional[np.ndarray] = None   # shape: [n_week_groups, P]
    clim_weeks: Optional[np.ndarray] = None  # shape: [n_week_groups]
    week_to_idx: Optional[Dict[int, int]] = None
    fallback_mean: Optional[np.ndarray] = None  # shape: [P]

    @property
    def use_clim_anom(self) -> bool:
        """Backward-compatible convenience flag."""
        return self.normalization_method == "clim_anom"


class SklearnAnomalyStandardizer:
    """
    Per-variable transform with three normalization options:

      clim_anom:
          raw -> weekly climatology anomaly at each grid cell -> StandardScaler per grid cell

      gridcell:
          raw -> StandardScaler per grid cell
          This is the previous non-climatology behavior.

      global:
          raw -> one StandardScaler per variable across all times and valid grid cells

    Fit is done ONLY on the pre-rollout period.
    """

    def __init__(
        self,
        *,
        normalization_methods: Optional[Dict[str, str]] = None,
        default_normalization: str = "gridcell",
    ):
        if default_normalization not in VALID_NORMALIZATION_METHODS:
            raise ValueError(
                f"default_normalization must be one of {sorted(VALID_NORMALIZATION_METHODS)}, "
                f"got {default_normalization!r}."
            )

        self.normalization_methods = normalization_methods or {}
        self.default_normalization = default_normalization
        self.params: Dict[str, VarTransformParams] = {}

    def _method_for_var(self, var: str) -> str:
        method = self.normalization_methods.get(var, self.default_normalization)
        if method not in VALID_NORMALIZATION_METHODS:
            raise ValueError(
                f"normalization_methods[{var!r}] must be one of "
                f"{sorted(VALID_NORMALIZATION_METHODS)}, got {method!r}."
            )
        return method

    def fit(self, var: str, x2d_train: np.ndarray, time_train: np.ndarray):
        """
        x2d_train: [T_train, P]
        time_train: [T_train]
        """
        method = self._method_for_var(var)

        if method == "clim_anom":
            weeks = _get_week_index(time_train)
            unique_weeks = np.unique(weeks)
            week_to_idx = {int(w): i for i, w in enumerate(unique_weeks)}

            P = x2d_train.shape[1]
            clim_mean = np.zeros((len(unique_weeks), P), dtype=np.float32)

            for w in unique_weeks:
                mask = weeks == w
                clim_mean[week_to_idx[int(w)]] = x2d_train[mask].mean(axis=0).astype(np.float32)

            fallback_mean = clim_mean.mean(axis=0).astype(np.float32)

            anom_train = np.empty_like(x2d_train, dtype=np.float32)
            for w in unique_weeks:
                mask = weeks == w
                anom_train[mask] = x2d_train[mask] - clim_mean[week_to_idx[int(w)]]

            scaler = StandardScaler()
            scaler.fit(anom_train)

            self.params[var] = VarTransformParams(
                scaler=scaler,
                normalization_method="clim_anom",
                clim_mean=clim_mean,
                clim_weeks=unique_weeks.astype(np.int16),
                week_to_idx=week_to_idx,
                fallback_mean=fallback_mean,
            )

        elif method == "gridcell":
            scaler = StandardScaler()
            scaler.fit(x2d_train)

            self.params[var] = VarTransformParams(
                scaler=scaler,
                normalization_method="gridcell",
            )

        elif method == "global":
            scaler = StandardScaler()
            scaler.fit(x2d_train.reshape(-1, 1))

            self.params[var] = VarTransformParams(
                scaler=scaler,
                normalization_method="global",
            )

        else:
            raise ValueError(f"Unexpected normalization method: {method!r}")

    def transform(self, var: str, x2d: np.ndarray, time_vals: np.ndarray) -> np.ndarray:
        """
        x2d: [T, P]
        """
        p = self.params[var]

        if p.normalization_method == "gridcell":
            return p.scaler.transform(x2d).astype(np.float32)

        if p.normalization_method == "global":
            original_shape = x2d.shape
            out = p.scaler.transform(x2d.reshape(-1, 1)).reshape(original_shape)
            return out.astype(np.float32)

        if p.normalization_method == "clim_anom":
            weeks = _get_week_index(time_vals)
            out = np.empty_like(x2d, dtype=np.float32)

            for w in np.unique(weeks):
                mask = weeks == w
                if int(w) in p.week_to_idx:
                    mu = p.clim_mean[p.week_to_idx[int(w)]]
                else:
                    mu = p.fallback_mean
                out[mask] = x2d[mask] - mu

            out = p.scaler.transform(out)
            return out.astype(np.float32)

        raise ValueError(f"Unexpected normalization method: {p.normalization_method!r}")

    def inverse_transform(self, var: str, x2d_scaled: np.ndarray, time_vals: np.ndarray) -> np.ndarray:
        """
        Invert transformed data back to raw values.

        x2d_scaled: [T, P]
        returns: raw-space [T, P]
        """
        p = self.params[var]

        if p.normalization_method == "gridcell":
            return p.scaler.inverse_transform(x2d_scaled).astype(np.float32)

        if p.normalization_method == "global":
            original_shape = x2d_scaled.shape
            out = p.scaler.inverse_transform(x2d_scaled.reshape(-1, 1)).reshape(original_shape)
            return out.astype(np.float32)

        if p.normalization_method == "clim_anom":
            x2d_unscaled = p.scaler.inverse_transform(x2d_scaled)

            weeks = _get_week_index(time_vals)
            out = np.empty_like(x2d_unscaled, dtype=np.float32)

            for w in np.unique(weeks):
                mask = weeks == w
                if int(w) in p.week_to_idx:
                    mu = p.clim_mean[p.week_to_idx[int(w)]]
                else:
                    mu = p.fallback_mean
                out[mask] = x2d_unscaled[mask] + mu

            return out.astype(np.float32)

        raise ValueError(f"Unexpected normalization method: {p.normalization_method!r}")


class LoadDataset(Dataset):
    def __init__(
        self,
        region: str,
        var_names: List[str],
        start_date: str = "1979-10-07",
        end_date: str = "2022-10-02",
        *,
        n_rollout_weeks: int = 26,
        use_clim_anom: bool = False,
        normalization_methods: Optional[Dict[str, str]] = None,
        default_normalization: str = "gridcell",
    ):
        self.region = region
        self.var_names = var_names
        self.start_date = start_date
        self.end_date = end_date
        self.n_rollout_weeks = int(n_rollout_weeks)
        self.use_clim_anom = use_clim_anom

        # Backward compatibility: if old code passes use_clim_anom=True and no
        # per-variable methods are supplied, use clim_anom for all variables.
        if normalization_methods is None and use_clim_anom:
            normalization_methods = {v: "clim_anom" for v in var_names}
            default_normalization = "clim_anom"

        self.normalization_methods = normalization_methods or {}
        self.default_normalization = default_normalization

        data_path = (
            DATA_ROOT / "regions" / self.region / "processed"
            / f"{self.region}_weekly_19791007_20241006_8km.nc"
        )
        ds = xr.open_dataset(data_path)
        ds = ds[self.var_names].sel(time=slice(self.start_date, self.end_date))

        valid_mask_2d = None
        for v in self.var_names:
            da = _ensure_time_yx(ds[v], ds["time"])
            this_valid = ~np.all(np.isnan(da.values), axis=0)
            valid_mask_2d = this_valid if valid_mask_2d is None else (valid_mask_2d & this_valid)

        self.valid_mask_2d = valid_mask_2d
        self.valid_mask_1d = valid_mask_2d.reshape(-1)

        T = ds.sizes["time"]
        if self.n_rollout_weeks < 0:
            raise ValueError("n_rollout_weeks must be >= 0.")
        if T <= self.n_rollout_weeks + 1:
            raise ValueError(
                f"Not enough timesteps (T={T}) for n_rollout_weeks={self.n_rollout_weeks} "
                "and at least one X->Y pair."
            )

        # Fit excludes final rollout period
        fit_end = T - self.n_rollout_weeks

        time_vals = ds["time"].values
        time_fit = time_vals[:fit_end]

        # Store these in case you want them later
        self.time_vals = time_vals
        self.time_fit = time_fit
        self.fit_end = fit_end

        raw_2d: Dict[str, np.ndarray] = {}
        for v in self.var_names:
            da = _ensure_time_yx(ds[v], ds["time"])
            arr = da.values.astype(np.float32)                     # [T, y, x]
            raw_2d[v] = arr.reshape(T, -1)[:, self.valid_mask_1d]  # [T, P]

        transformer = SklearnAnomalyStandardizer(
            normalization_methods=self.normalization_methods,
            default_normalization=self.default_normalization,
        )

        for v in self.var_names:
            transformer.fit(v, raw_2d[v][:fit_end], time_fit)

        self.transformer = transformer

        # Metadata you can save/use for inversion later
        self.scaler_params = {}
        for v in self.var_names:
            p = transformer.params[v]
            self.scaler_params[v] = {
                "normalization_method": p.normalization_method,
                "mean_": p.scaler.mean_.copy(),
                "scale_": p.scaler.scale_.copy(),
                "var_": p.scaler.var_.copy(),
                "use_clim_anom": p.use_clim_anom,
                "clim_mean": None if p.clim_mean is None else p.clim_mean.copy(),
                "clim_weeks": None if p.clim_weeks is None else p.clim_weeks.copy(),
                "fallback_mean": None if p.fallback_mean is None else p.fallback_mean.copy(),
            }

        scaled_vars = []
        for v in self.var_names:
            x_scaled = transformer.transform(v, raw_2d[v], time_vals)
            scaled_vars.append(torch.from_numpy(x_scaled))

        dat = torch.stack(scaled_vars, dim=0)  # [n_var, T, P]

        self.X = dat[:, :-1, :].transpose(0, 1).float()  # [T-1, n_var, P]
        self.Y = dat[:,  1:, :].transpose(0, 1).float()

        y_space = ds["y"].values
        x_space = ds["x"].values
        x_space2, y_space2 = np.meshgrid(x_space, y_space)
        self.y_space = torch.tensor(y_space2.reshape(-1)[self.valid_mask_1d], dtype=torch.float32)
        self.x_space = torch.tensor(x_space2.reshape(-1)[self.valid_mask_1d], dtype=torch.float32)

    def inverse_transform_var(
        self,
        var_name: str,
        x2d_scaled: np.ndarray,
        time_vals: np.ndarray,
    ) -> np.ndarray:
        """
        Convert one variable from transformed space back to raw space.

        Parameters
        ----------
        var_name : str
        x2d_scaled : np.ndarray
            [T, P]
        time_vals : np.ndarray
            matching time stamps for those T rows
        """
        return self.transformer.inverse_transform(var_name, x2d_scaled, time_vals)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, index):
        return self.X[index], self.Y[index]


class DataModule(pl.LightningDataModule):
    def __init__(
        self,
        region: str,
        var_names: List[str],
        start_date: str = "1979-10-07",
        end_date: str = "2022-10-02",
        batch_size: int = 32,
        *,
        n_rollout_weeks: int = 26,
        use_clim_anom: bool = False,
        normalization_methods: Optional[Dict[str, str]] = None,
        default_normalization: str = "gridcell",
    ):
        super().__init__()
        self.region = region
        self.var_names = var_names
        self.start_date = start_date
        self.end_date = end_date
        self.batch_size = batch_size
        self.n_rollout_weeks = int(n_rollout_weeks)
        self.use_clim_anom = use_clim_anom
        self.normalization_methods = normalization_methods or {}
        self.default_normalization = default_normalization

        self.dataset = LoadDataset(
            region=self.region,
            var_names=self.var_names,
            start_date=self.start_date,
            end_date=self.end_date,
            n_rollout_weeks=self.n_rollout_weeks,
            use_clim_anom=self.use_clim_anom,
            normalization_methods=normalization_methods,
            default_normalization=self.default_normalization,
        )

    def setup(self, stage=None):
        self.train_set = self.dataset
        self.val_set = self.dataset

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False)

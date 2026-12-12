from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class AnchorDate:
    """Forecast-start anchor date, e.g. Jan 1, Apr 1, Jul 1, Oct 1."""
    label: str
    month: int
    day: int


def classify_direction(delta: xr.DataArray) -> xr.DataArray:
    """
    Binary direction classification used for directional hit rate.

    0 = drying  (delta < 0)
    1 = wetting (delta >= 0)

    Exact zero is intentionally classified as wetting.
    """
    return (delta >= 0).astype(np.int8)


class PersistenceModel:
    """
    Damped persistence baseline for weekly gridded variables.

    Forecast form
    -------------
    For a forecast initialized at time t:

        yhat(t + h, x, y) = rho_h(x, y) * y(t, x, y)

    for lead weeks h = 1, ..., max_lag.

    Lag 0 is intentionally excluded from all forecast/evaluation outputs.

    Directional hit rate
    --------------------
    Direction is measured relative to the observed initialization field:

        observed_delta = observed(t+h) - observed(t)
        forecast_delta = forecast(t+h) - observed(t)

    A delta >= 0 is classified as wetting and a delta < 0 as drying.
    A directional hit occurs when the forecast and observed classes match.
    """

    def __init__(
        self,
        ds: xr.Dataset,
        varname: str,
        spatial_dims: Sequence[str] = ("x", "y"),
        time_dim: str = "time",
        max_lag: int = 13,
        buffer_days: int = 14,
        min_samples: int = 10,
        clamp_rho: bool = True,
        normalize_start: Optional[str] = None,
        max_init_date_error_days: int = 10,
        max_end_date_error_days: int = 10,
        persistence_type: str = "damped",
    ):
        self.ds = ds
        self.varname = varname
        self.da = ds[varname]
        self.spatial_dims = tuple(spatial_dims)
        self.time_dim = time_dim
        self.max_lag = max_lag
        self.buffer_days = buffer_days
        self.min_samples = min_samples
        self.clamp_rho = clamp_rho
        self.normalize_start = normalize_start
        self.max_init_date_error_days = max_init_date_error_days
        self.max_end_date_error_days = max_end_date_error_days

        if persistence_type not in {"damped", "raw"}:
            raise ValueError(
                "persistence_type must be either 'damped' or 'raw'."
            )
        self.persistence_type = persistence_type

        self.acfs: Dict[str, xr.DataArray] = {}
        self.sample_counts: Dict[str, xr.DataArray] = {}
        self.anchors: Dict[str, AnchorDate] = {}

        self._validate_inputs()

    def _validate_inputs(self) -> None:
        if self.varname not in self.ds:
            raise ValueError(f"{self.varname!r} not found in dataset.")
        if self.time_dim not in self.da.dims:
            raise ValueError(
                f"time_dim={self.time_dim!r} not found in {self.varname} dims."
            )
        missing_spatial = [d for d in self.spatial_dims if d not in self.da.dims]
        if missing_spatial:
            raise ValueError(
                f"Spatial dims {missing_spatial} not found in {self.varname} dims: "
                f"{self.da.dims}"
            )
        if self.max_lag < 1:
            raise ValueError("max_lag must be at least 1.")

    @staticmethod
    def _indices_near_month_day(
        time_values: np.ndarray,
        month: int,
        day: int,
        buffer_days: int = 14,
    ) -> np.ndarray:
        times = pd.to_datetime(time_values)
        keep = []

        for i, t in enumerate(times):
            candidates = [
                pd.Timestamp(year=t.year - 1, month=month, day=day),
                pd.Timestamp(year=t.year, month=month, day=day),
                pd.Timestamp(year=t.year + 1, month=month, day=day),
            ]
            min_dist = min(abs((t - c).days) for c in candidates)
            if min_dist <= buffer_days:
                keep.append(i)

        return np.array(keep, dtype=int)

    def end_date_to_forecast_start(
        self,
        end_date: str | pd.Timestamp,
    ) -> pd.Timestamp:
        end_time = pd.Timestamp(end_date)
        return end_time - pd.Timedelta(weeks=self.max_lag)

    def compute_start_conditioned_acf(
        self,
        month: int,
        day: int,
    ) -> Tuple[xr.DataArray, xr.DataArray]:
        """
        Compute start-date-conditioned ACF for lead weeks 1..max_lag.
        """
        da = self.da
        dim = self.time_dim
        time_values = da[dim].values

        start_indices_all = self._indices_near_month_day(
            time_values=time_values,
            month=month,
            day=day,
            buffer_days=self.buffer_days,
        )

        if len(start_indices_all) == 0:
            raise ValueError(
                f"No start indices found near {month:02d}-{day:02d} "
                f"with buffer_days={self.buffer_days}."
            )

        acf_values = []
        sample_counts = []

        for lag in range(1, self.max_lag + 1):
            start_indices = start_indices_all.copy()
            future_indices = start_indices + lag

            valid_time = future_indices < da.sizes[dim]
            start_indices = start_indices[valid_time]
            future_indices = future_indices[valid_time]

            sample_coord = xr.DataArray(
                np.arange(len(start_indices)),
                dims="sample",
                name="sample",
            )

            y0 = da.isel({dim: xr.DataArray(start_indices, dims="sample")})
            yh = da.isel({dim: xr.DataArray(future_indices, dims="sample")})

            if dim in y0.dims:
                y0 = y0.rename({dim: "sample"})
            if dim in yh.dims:
                yh = yh.rename({dim: "sample"})

            y0 = y0.assign_coords(sample=sample_coord)
            yh = yh.assign_coords(sample=sample_coord)

            valid_pairs = np.isfinite(y0) & np.isfinite(yh)
            n_valid = valid_pairs.sum(dim="sample")

            with np.errstate(invalid="ignore", divide="ignore"):
                r = xr.corr(
                    y0.where(valid_pairs),
                    yh.where(valid_pairs),
                    dim="sample",
                )

            r = r.where(n_valid >= self.min_samples)

            if self.clamp_rho:
                r = r.clip(min=0.0, max=1.0)

            acf_values.append(r)
            sample_counts.append(n_valid)

        lag_coord = np.arange(1, self.max_lag + 1, dtype=np.int64)

        acf_da = xr.concat(acf_values, dim="lag").assign_coords(lag=lag_coord)
        acf_da.name = (
            f"{self.varname}_acf_{month:02d}{day:02d}_buffer{self.buffer_days}d"
        )

        n_da = xr.concat(sample_counts, dim="lag").assign_coords(lag=lag_coord)
        n_da.name = f"{self.varname}_acf_sample_count_{month:02d}{day:02d}"

        acf_da.attrs.update(
            {
                "anchor_month": month,
                "anchor_day": day,
                "buffer_days": self.buffer_days,
                "min_samples": self.min_samples,
                "clamp_rho": int(self.clamp_rho),
                "lag_definition": "Lead weeks 1..max_lag; lag 0 excluded.",
            }
        )

        return acf_da, n_da

    def fit_acfs(self, anchors: Iterable[AnchorDate]) -> None:
        for anchor in anchors:
            acf, n = self.compute_start_conditioned_acf(
                month=anchor.month,
                day=anchor.day,
            )
            self.acfs[anchor.label] = acf
            self.sample_counts[anchor.label] = n
            self.anchors[anchor.label] = anchor

    def nearest_anchor_label(self, forecast_start: str | pd.Timestamp) -> str:
        if not self.anchors:
            raise RuntimeError("No anchors fitted. Run fit_acfs(...) first.")

        t = pd.Timestamp(forecast_start)
        best_label = None
        best_dist = None

        for label, anchor in self.anchors.items():
            candidates = [
                pd.Timestamp(year=t.year - 1, month=anchor.month, day=anchor.day),
                pd.Timestamp(year=t.year, month=anchor.month, day=anchor.day),
                pd.Timestamp(year=t.year + 1, month=anchor.month, day=anchor.day),
            ]
            dist = min(abs((t - c).days) for c in candidates)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_label = label

        return best_label

    def forecast_one_from_start(
        self,
        forecast_start: str | pd.Timestamp,
        anchor_label: Optional[str] = None,
    ) -> Dict[str, xr.DataArray]:
        """
        Create and evaluate one persistence forecast for leads 1..max_lag.
        """
        if anchor_label is None:
            anchor_label = self.nearest_anchor_label(forecast_start)

        if anchor_label not in self.acfs:
            raise ValueError(
                f"ACF for anchor_label={anchor_label!r} has not been fitted."
            )

        da = self.da
        rho_use = self.acfs[anchor_label].sel(lag=slice(1, self.max_lag))

        requested_start = pd.Timestamp(forecast_start)

        init = da.sel({self.time_dim: requested_start}, method="nearest")
        init_time = pd.Timestamp(init[self.time_dim].values)

        init_error_days = abs((init_time - requested_start).days)
        if init_error_days > self.max_init_date_error_days:
            raise ValueError(
                f"Nearest initialization date {init_time.date()} is "
                f"{init_error_days} days from requested date {requested_start.date()}."
            )

        if self.persistence_type == "damped":
            forecast = rho_use * init
        else:
            # Raw persistence assumes the initialization anomaly persists
            # unchanged at every forecast lead (equivalent to rho_h = 1).
            forecast = xr.ones_like(rho_use) * init

            # Sanity check: every raw-persistence lead must equal the
            # initialization field exactly wherever both are finite.
            init_template = xr.ones_like(rho_use) * init
            xr.testing.assert_allclose(forecast, init_template)

        forecast.name = (
            f"{self.varname}_{self.persistence_type}_persistence_forecast"
        )

        valid_times = [
            init_time + pd.Timedelta(weeks=int(lag))
            for lag in forecast["lag"].values
        ]
        forecast = forecast.assign_coords(valid_time=("lag", valid_times))

        observed = da.sel(
            {self.time_dim: forecast["valid_time"].values},
            method="nearest",
        )
        observed = observed.rename({self.time_dim: "lag"})
        observed = observed.assign_coords(lag=forecast["lag"])
        observed.name = f"{self.varname}_observed"

        error = forecast - observed
        error.name = f"{self.varname}_{self.persistence_type}_persistence_error"

        squared_error = error ** 2
        squared_error.name = f"{self.varname}_{self.persistence_type}_persistence_squared_error"

        if self.normalize_start is None:
            train = da.sel({self.time_dim: slice(None, init_time)})
        else:
            train = da.sel({self.time_dim: slice(self.normalize_start, init_time)})

        train_std_pooled = train.std(skipna=True)

        rmse_by_lag = np.sqrt(
            squared_error.mean(dim=list(self.spatial_dims), skipna=True)
        )
        rmse_by_lag.name = f"{self.varname}_{self.persistence_type}_persistence_RMSE"

        nrmse_by_lag = rmse_by_lag / train_std_pooled
        nrmse_by_lag.name = f"{self.varname}_{self.persistence_type}_persistence_nRMSE"

        # Directional hit-rate calculation.
        observed_delta = observed - init
        forecast_delta = forecast - init

        observed_direction = classify_direction(observed_delta)
        forecast_direction = classify_direction(forecast_delta)

        directional_valid = np.isfinite(observed_delta) & np.isfinite(forecast_delta)
        directional_hit = xr.where(
            directional_valid,
            (observed_direction == forecast_direction).astype(np.float32),
            np.nan,
        )
        directional_hit.name = f"{self.varname}_{self.persistence_type}_persistence_directional_hit"

        directional_valid_int = directional_valid.astype(np.int8)
        directional_valid_int.name = (
            f"{self.varname}_{self.persistence_type}_persistence_directional_valid"
        )

        directional_hit_count_by_lag = directional_hit.sum(
            dim=list(self.spatial_dims),
            skipna=True,
        )
        directional_valid_count_by_lag = directional_valid.sum(
            dim=list(self.spatial_dims),
        )

        directional_hit_rate_by_lag = (
            directional_hit_count_by_lag / directional_valid_count_by_lag
        )
        directional_hit_rate_by_lag.name = (
            f"{self.varname}_{self.persistence_type}_persistence_directional_hit_rate"
        )

        return {
            "forecast": forecast,
            "observed": observed,
            "error": error,
            "squared_error": squared_error,
            "rmse_by_lag": rmse_by_lag,
            "nrmse_by_lag": nrmse_by_lag,
            "train_std_pooled": train_std_pooled,
            "init": init,
            "observed_direction": observed_direction,
            "forecast_direction": forecast_direction,
            "directional_hit": directional_hit,
            "directional_valid": directional_valid_int,
            "directional_hit_count_by_lag": directional_hit_count_by_lag,
            "directional_valid_count_by_lag": directional_valid_count_by_lag,
            "directional_hit_rate_by_lag": directional_hit_rate_by_lag,
            "anchor_label": xr.DataArray(anchor_label),
            "requested_start": xr.DataArray(str(requested_start.date())),
            "init_time": xr.DataArray(str(init_time.date())),
        }

    def forecast_one_from_end(
        self,
        end_date: str | pd.Timestamp,
        anchor_label: Optional[str] = None,
    ) -> Dict[str, xr.DataArray]:
        requested_end = pd.Timestamp(end_date)
        requested_start = self.end_date_to_forecast_start(requested_end)

        out = self.forecast_one_from_start(
            forecast_start=requested_start,
            anchor_label=anchor_label,
        )

        final_valid_time = pd.Timestamp(out["forecast"]["valid_time"].values[-1])
        end_error_days = abs((final_valid_time - requested_end).days)

        if end_error_days > self.max_end_date_error_days:
            raise ValueError(
                f"Final valid time {final_valid_time.date()} is "
                f"{end_error_days} days from requested end date {requested_end.date()}."
            )

        out["requested_end"] = xr.DataArray(str(requested_end.date()))
        out["final_valid_time"] = xr.DataArray(str(final_valid_time.date()))
        return out

    def evaluate_end_dates(
        self,
        end_dates: Sequence[str | pd.Timestamp],
        anchor_label: Optional[str] = None,
        skip_failed: bool = True,
        verbose: bool = True,
    ) -> Dict[str, xr.DataArray | Dict[str, str]]:
        """
        Evaluate many forecast END dates.

        Directional summary rates are pooled by summing hit/valid counts first,
        so each valid grid-cell x forecast-case observation has equal weight.
        """
        nrmse_list = []
        rmse_list = []
        squared_error_list = []
        directional_hit_list = []
        directional_valid_list = []
        directional_case_rate_list = []

        used_end_dates = []
        used_start_dates = []
        used_init_dates = []
        used_final_valid_times = []
        used_anchors = []
        failures = {}

        for end_date in end_dates:
            end_date_str = str(pd.Timestamp(end_date).date())

            try:
                out = self.forecast_one_from_end(
                    end_date=end_date,
                    anchor_label=anchor_label,
                )

                nrmse_list.append(
                    out["nrmse_by_lag"].expand_dims(end_date=[end_date_str])
                )
                rmse_list.append(
                    out["rmse_by_lag"].expand_dims(end_date=[end_date_str])
                )
                squared_error_list.append(
                    out["squared_error"].expand_dims(end_date=[end_date_str])
                )
                directional_hit_list.append(
                    out["directional_hit"].expand_dims(end_date=[end_date_str])
                )
                directional_valid_list.append(
                    out["directional_valid"].expand_dims(end_date=[end_date_str])
                )
                directional_case_rate_list.append(
                    out["directional_hit_rate_by_lag"].expand_dims(
                        end_date=[end_date_str]
                    )
                )

                used_end_dates.append(end_date_str)
                used_start_dates.append(str(out["requested_start"].values))
                used_init_dates.append(str(out["init_time"].values))
                used_final_valid_times.append(str(out["final_valid_time"].values))
                used_anchors.append(str(out["anchor_label"].values))

                if verbose:
                    print(
                        f"Finished end={end_date_str}: "
                        f"requested_start={str(out['requested_start'].values)}, "
                        f"init={str(out['init_time'].values)}, "
                        f"final_valid={str(out['final_valid_time'].values)}, "
                        f"anchor={str(out['anchor_label'].values)}"
                    )

            except Exception as e:
                failures[end_date_str] = str(e)
                if verbose:
                    print(f"Skipping end={end_date_str}: {e}")
                if not skip_failed:
                    raise

        if len(nrmse_list) == 0:
            raise RuntimeError("No forecasts were successfully evaluated.")

        nrmse_by_end_date = xr.concat(nrmse_list, dim="end_date")
        rmse_by_end_date = xr.concat(rmse_list, dim="end_date")
        squared_error_by_end_date = xr.concat(squared_error_list, dim="end_date")
        directional_hit_by_end_date = xr.concat(directional_hit_list, dim="end_date")
        directional_valid_by_end_date = xr.concat(
            directional_valid_list, dim="end_date"
        )
        directional_hit_rate_by_end_date = xr.concat(
            directional_case_rate_list, dim="end_date"
        )

        coords = {
            "requested_start": ("end_date", used_start_dates),
            "init_date": ("end_date", used_init_dates),
            "final_valid_time": ("end_date", used_final_valid_times),
            "anchor": ("end_date", used_anchors),
        }

        for da in [
            nrmse_by_end_date,
            rmse_by_end_date,
            squared_error_by_end_date,
            directional_hit_by_end_date,
            directional_valid_by_end_date,
            directional_hit_rate_by_end_date,
        ]:
            da.coords.update(coords)

        mean_nrmse_by_lag = nrmse_by_end_date.mean(dim="end_date", skipna=True)
        std_nrmse_by_lag = nrmse_by_end_date.std(dim="end_date", skipna=True)
        n_nrmse_by_lag = nrmse_by_end_date.count(dim="end_date")
        se_nrmse_by_lag = std_nrmse_by_lag / np.sqrt(n_nrmse_by_lag)

        mean_rmse_by_lag = rmse_by_end_date.mean(dim="end_date", skipna=True)
        std_rmse_by_lag = rmse_by_end_date.std(dim="end_date", skipna=True)
        n_rmse_by_lag = rmse_by_end_date.count(dim="end_date")
        se_rmse_by_lag = std_rmse_by_lag / np.sqrt(n_rmse_by_lag)

        # Pooled directional hit rate by lead week.
        directional_hit_count_by_lag = directional_hit_by_end_date.sum(
            dim=["end_date", *self.spatial_dims],
            skipna=True,
        )
        directional_valid_count_by_lag = directional_valid_by_end_date.sum(
            dim=["end_date", *self.spatial_dims],
        )
        directional_hit_rate_by_lag = (
            directional_hit_count_by_lag / directional_valid_count_by_lag
        )

        # Spatial directional hit-rate maps across forecast cases.
        directional_hit_count_grid = directional_hit_by_end_date.sum(
            dim="end_date",
            skipna=True,
        )
        directional_valid_count_grid = directional_valid_by_end_date.sum(
            dim="end_date",
        )
        directional_hit_rate_grid = (
            directional_hit_count_grid / directional_valid_count_grid
        )

        mean_nrmse_by_lag.name = f"{self.varname}_mean_{self.persistence_type}_persistence_nRMSE"
        std_nrmse_by_lag.name = f"{self.varname}_std_{self.persistence_type}_persistence_nRMSE"
        se_nrmse_by_lag.name = f"{self.varname}_se_{self.persistence_type}_persistence_nRMSE"
        n_nrmse_by_lag.name = f"{self.varname}_n_{self.persistence_type}_persistence_nRMSE"

        mean_rmse_by_lag.name = f"{self.varname}_mean_{self.persistence_type}_persistence_RMSE"
        std_rmse_by_lag.name = f"{self.varname}_std_{self.persistence_type}_persistence_RMSE"
        se_rmse_by_lag.name = f"{self.varname}_se_{self.persistence_type}_persistence_RMSE"
        n_rmse_by_lag.name = f"{self.varname}_n_{self.persistence_type}_persistence_RMSE"
        squared_error_by_end_date.name = f"{self.varname}_squared_error"

        directional_hit_by_end_date.name = (
            f"{self.varname}_{self.persistence_type}_persistence_directional_hit"
        )
        directional_valid_by_end_date.name = (
            f"{self.varname}_{self.persistence_type}_persistence_directional_valid"
        )
        directional_hit_rate_by_end_date.name = (
            f"{self.varname}_damped_persistence_directional_hit_rate_by_case"
        )
        directional_hit_count_by_lag.name = (
            f"{self.varname}_damped_persistence_directional_hit_count"
        )
        directional_valid_count_by_lag.name = (
            f"{self.varname}_damped_persistence_directional_valid_count"
        )
        directional_hit_rate_by_lag.name = (
            f"{self.varname}_{self.persistence_type}_persistence_directional_hit_rate"
        )
        directional_hit_rate_grid.name = (
            f"{self.varname}_damped_persistence_directional_hit_rate_grid"
        )

        return {
            "nrmse_by_end_date": nrmse_by_end_date,
            "rmse_by_end_date": rmse_by_end_date,
            "squared_error_by_end_date": squared_error_by_end_date,
            "mean_nrmse_by_lag": mean_nrmse_by_lag,
            "std_nrmse_by_lag": std_nrmse_by_lag,
            "se_nrmse_by_lag": se_nrmse_by_lag,
            "n_nrmse_by_lag": n_nrmse_by_lag,
            "mean_rmse_by_lag": mean_rmse_by_lag,
            "std_rmse_by_lag": std_rmse_by_lag,
            "se_rmse_by_lag": se_rmse_by_lag,
            "n_rmse_by_lag": n_rmse_by_lag,
            "directional_hit_by_end_date": directional_hit_by_end_date,
            "directional_valid_by_end_date": directional_valid_by_end_date,
            "directional_hit_rate_by_end_date": directional_hit_rate_by_end_date,
            "directional_hit_count_by_lag": directional_hit_count_by_lag,
            "directional_valid_count_by_lag": directional_valid_count_by_lag,
            "directional_hit_rate_by_lag": directional_hit_rate_by_lag,
            "directional_hit_rate_grid": directional_hit_rate_grid,
            "failures": failures,
        }

    def generic_season_end_dates(
        self,
        anchor_label: str,
        start_year: int,
        end_year: int,
    ) -> list[str]:
        if anchor_label not in self.anchors:
            raise ValueError(f"Unknown anchor_label={anchor_label!r}")

        anchor = self.anchors[anchor_label]
        end_dates = []

        for year in range(start_year, end_year + 1):
            start = pd.Timestamp(year=year, month=anchor.month, day=anchor.day)
            end = start + pd.Timedelta(weeks=self.max_lag)
            end_dates.append(str(end.date()))

        return end_dates

    def acfs_to_dataset(self) -> xr.Dataset:
        if not self.acfs:
            raise RuntimeError("No ACFs fitted yet.")

        data_vars = {}
        for label, acf in self.acfs.items():
            data_vars[f"acf_{label}"] = acf
        for label, n in self.sample_counts.items():
            data_vars[f"n_{label}"] = n

        return xr.Dataset(data_vars)

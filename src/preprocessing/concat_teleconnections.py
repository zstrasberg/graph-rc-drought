"""
Append spatially uniform, time-varying teleconnection fields to weekly regional
NetCDF files.

Supported source formats
------------------------
1. ``date_value``
   A CSV with a Date column and one value column, such as nina34.anom.csv.

2. ``year_month_csv``
   A comma-separated table with columns Year, Jan, ..., Dec, such as csu_amo.csv.

3. ``year_month_whitespace``
   A whitespace-separated table with columns Year, Jan, ..., Dec. Leading text
   before the header is allowed, such as ersst_pdo.txt.

Each teleconnection has its own configurable lag list. A 0-week field is always
created even when 0 is not explicitly included in the configured lags.

Lag convention
--------------
At model date t, ``INDEX_Lweek`` stores the linearly interpolated index value at
``t - L weeks``.

The resulting field is constant across valid grid cells at each timestep and is
NaN outside the spatial mask defined by MASK_VAR.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence
import os

import numpy as np
import pandas as pd
import xarray as xr

from src.paths import DATA_ROOT


MONTH_COLUMNS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


@dataclass(frozen=True)
class TeleconnectionConfig:
    """Configuration for one teleconnection index."""

    name: str
    path: str | Path
    file_format: Literal[
        "date_value",
        "year_month_csv",
        "year_month_whitespace",
    ]
    lag_weeks: Sequence[int | float] = (0,)
    units: str = "index value"
    missing_values: Sequence[float] = (-9999.0, -99.99, 99.99)

    def normalized_lags(self) -> tuple[int | float, ...]:
        """Return unique lags in input order, always including 0 first."""
        lags: list[int | float] = [0]
        for lag in self.lag_weeks:
            lag_float = float(lag)
            if lag_float < 0:
                raise ValueError(
                    f"Lag weeks must be nonnegative for {self.name}; got {lag}."
                )
            normalized: int | float = int(lag_float) if lag_float.is_integer() else lag_float
            if normalized not in lags:
                lags.append(normalized)
        return tuple(lags)


@dataclass
class TeleconnectionConcatenator:
    """Create and append lagged, spatially constant teleconnection fields."""

    project_root: str | Path = DATA_ROOT
    regions: Sequence[str] = field(
        default_factory=lambda: (
            "san_joaquin",
            "white_yampa",
            "rio_grande_elephant_butte",
            "smoky_hill",
            "puget_sound",
        )
    )
    filename_template: str = (
        "regions/{region}/processed/"
        "{region}_weekly_19791007_20221002.nc"
    )
    time_dim: str = "time"
    y_dim: str = "y"
    x_dim: str = "x"
    mask_var: str = "PREC_ACC_NC"

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)

    # ------------------------------------------------------------------
    # Paths and NetCDF helpers
    # ------------------------------------------------------------------
    def resolve_path(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.project_root / path

    def region_path(self, region: str) -> Path:
        return self.resolve_path(self.filename_template.format(region=region))

    def open_region_dataset(self, region: str) -> xr.Dataset:
        path = self.region_path(region)
        if not path.exists():
            raise FileNotFoundError(f"Region file not found: {path}")
        return xr.open_dataset(path, decode_times=True)

    def get_dataset_dates(self, ds: xr.Dataset) -> pd.DatetimeIndex:
        if self.time_dim not in ds.coords and self.time_dim not in ds.dims:
            raise KeyError(f"Dataset does not have a '{self.time_dim}' coordinate/dim.")
        return pd.DatetimeIndex(pd.to_datetime(ds[self.time_dim].values))

    # ------------------------------------------------------------------
    # Teleconnection file readers
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_monthly_long_table(
        table: pd.DataFrame,
        missing_values: Sequence[float],
        source_path: Path,
    ) -> pd.Series:
        """Convert a Year x Jan-Dec table to a monthly DatetimeIndex series."""
        table.columns = [str(c).strip().title() for c in table.columns]

        required = {"Year", *MONTH_COLUMNS}
        missing_columns = required.difference(table.columns)
        if missing_columns:
            raise KeyError(
                f"Monthly table {source_path} is missing columns "
                f"{sorted(missing_columns)}. Found: {list(table.columns)}"
            )

        table = table[["Year", *MONTH_COLUMNS]].copy()
        table["Year"] = pd.to_numeric(table["Year"], errors="coerce")
        table = table.dropna(subset=["Year"])
        table["Year"] = table["Year"].astype(int)

        long = table.melt(
            id_vars="Year",
            value_vars=MONTH_COLUMNS,
            var_name="Month",
            value_name="Value",
        )
        month_number = {month: i for i, month in enumerate(MONTH_COLUMNS, start=1)}
        long["MonthNumber"] = long["Month"].map(month_number)
        long["Value"] = pd.to_numeric(long["Value"], errors="coerce")
        long["Value"] = long["Value"].replace(list(missing_values), np.nan)
        long["Date"] = pd.to_datetime(
            {
                "year": long["Year"],
                "month": long["MonthNumber"],
                "day": 1,
            }
        )
        long = long.dropna(subset=["Value"]).sort_values("Date")

        if long.empty:
            raise ValueError(f"No valid monthly values remain in {source_path}.")

        series = pd.Series(
            long["Value"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(long["Date"]),
            name="teleconnection",
        )
        return series[~series.index.duplicated(keep="first")]

    def _read_date_value(self, config: TeleconnectionConfig, path: Path) -> pd.Series:
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]

        date_matches = [c for c in df.columns if c.lower() == "date"]
        if not date_matches:
            raise KeyError(
                f"Expected a Date column in {path}. Found: {list(df.columns)}"
            )
        date_col = date_matches[0]

        value_matches = [c for c in df.columns if c.lower() == "value"]
        if value_matches:
            value_col = value_matches[0]
        else:
            non_date = [c for c in df.columns if c != date_col]
            if not non_date:
                raise KeyError(f"No value column found in {path}.")
            value_col = non_date[0]

        out = df[[date_col, value_col]].copy()
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
        out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
        out[value_col] = out[value_col].replace(list(config.missing_values), np.nan)
        out = out.dropna(subset=[date_col, value_col]).sort_values(date_col)

        if out.empty:
            raise ValueError(f"No valid values remain in {path}.")

        series = pd.Series(
            out[value_col].to_numpy(dtype=float),
            index=pd.DatetimeIndex(out[date_col]),
            name="teleconnection",
        )
        return series[~series.index.duplicated(keep="first")]

    def _read_year_month_csv(
        self,
        config: TeleconnectionConfig,
        path: Path,
    ) -> pd.Series:
        table = pd.read_csv(path, skipinitialspace=True)
        return self._clean_monthly_long_table(table, config.missing_values, path)

    def _read_year_month_whitespace(
        self,
        config: TeleconnectionConfig,
        path: Path,
    ) -> pd.Series:
        # Locate the real Year/Jan/.../Dec header so title or metadata lines are allowed.
        lines = path.read_text(encoding="utf-8").splitlines()
        header_row = next(
            (
                i for i, line in enumerate(lines)
                if line.strip().lower().startswith("year")
                and "jan" in line.lower()
                and "dec" in line.lower()
            ),
            None,
        )
        if header_row is None:
            raise ValueError(f"Could not find a Year Jan ... Dec header in {path}.")

        table = pd.read_csv(
            path,
            sep=r"\s+",
            skiprows=header_row,
            engine="python",
        )
        return self._clean_monthly_long_table(table, config.missing_values, path)

    def read_teleconnection(self, config: TeleconnectionConfig) -> pd.Series:
        path = self.resolve_path(config.path)
        if not path.exists():
            raise FileNotFoundError(f"Teleconnection file not found: {path}")

        readers = {
            "date_value": self._read_date_value,
            "year_month_csv": self._read_year_month_csv,
            "year_month_whitespace": self._read_year_month_whitespace,
        }
        return readers[config.file_format](config, path)

    # ------------------------------------------------------------------
    # Interpolation, naming, and spatial broadcasting
    # ------------------------------------------------------------------
    @staticmethod
    def _format_lag(lag_weeks: int | float) -> str:
        lag_float = float(lag_weeks)
        if lag_float.is_integer():
            return str(int(lag_float))
        return str(lag_float).replace(".", "p")

    def variable_name(self, index_name: str, lag_weeks: int | float) -> str:
        return f"{index_name}_{self._format_lag(lag_weeks)}week"

    def interpolate_to_dates(
        self,
        teleconnection: pd.Series,
        dataset_dates: pd.DatetimeIndex,
        lag_weeks: int | float,
    ) -> pd.Series:
        if len(dataset_dates) == 0:
            raise ValueError("Dataset has no dates to interpolate to.")

        target_dates = dataset_dates - pd.to_timedelta(float(lag_weeks) * 7.0, unit="D")

        if teleconnection.index.min() > target_dates.min():
            raise ValueError(
                f"Index starts at {teleconnection.index.min().date()}, but lag {lag_weeks} "
                f"requires coverage by {target_dates.min().date()}."
            )
        if teleconnection.index.max() < target_dates.max():
            raise ValueError(
                f"Index ends at {teleconnection.index.max().date()}, but lag {lag_weeks} "
                f"requires coverage through {target_dates.max().date()}."
            )

        combined_index = teleconnection.index.union(target_dates).sort_values()
        interpolated = teleconnection.reindex(combined_index).interpolate(method="time")
        values = interpolated.reindex(target_dates)
        values.index = dataset_dates
        values.name = "teleconnection_interpolated"
        return values

    def valid_grid_mask(self, ds: xr.Dataset) -> xr.DataArray:
        if self.mask_var not in ds:
            raise KeyError(
                f"Mask variable '{self.mask_var}' not found. "
                f"Available variables include: {list(ds.data_vars)[:20]}"
            )

        source = ds[self.mask_var]
        mask = source.notnull().any(dim=self.time_dim) if self.time_dim in source.dims else source.notnull()

        expected_dims = {self.y_dim, self.x_dim}
        if not expected_dims.issubset(mask.dims):
            raise ValueError(f"Expected mask dims {expected_dims}, but got {mask.dims}.")

        extra_dims = [d for d in mask.dims if d not in (self.y_dim, self.x_dim)]
        if extra_dims:
            mask = mask.any(dim=extra_dims)
        return mask.transpose(self.y_dim, self.x_dim)

    def make_constant_spatial_field(
        self,
        values_by_time: pd.Series,
        ds: xr.Dataset,
        mask: xr.DataArray,
    ) -> xr.DataArray:
        dates = self.get_dataset_dates(ds)
        if len(values_by_time) != len(dates):
            raise ValueError(
                f"Time-series length {len(values_by_time)} does not match "
                f"dataset time length {len(dates)}."
            )

        values = values_by_time.to_numpy(dtype=np.float32)
        data = np.broadcast_to(
            values[:, None, None],
            (ds.sizes[self.time_dim], ds.sizes[self.y_dim], ds.sizes[self.x_dim]),
        ).copy()
        data[:, ~mask.to_numpy()] = np.nan

        return xr.DataArray(
            data,
            dims=(self.time_dim, self.y_dim, self.x_dim),
            coords={
                self.time_dim: ds[self.time_dim],
                self.y_dim: ds[self.y_dim],
                self.x_dim: ds[self.x_dim],
            },
        ).astype("float32")

    # ------------------------------------------------------------------
    # Main processing
    # ------------------------------------------------------------------
    def add_all_to_region(
        self,
        region: str,
        configs: Sequence[TeleconnectionConfig],
        loaded_series: dict[str, pd.Series],
    ) -> None:
        path = self.region_path(region)
        tmp_path = path.with_suffix(path.suffix + ".tmp")

        print(f"\n[{region}] Opening {path}")
        ds = self.open_region_dataset(region)
        try:
            dates = self.get_dataset_dates(ds)
            mask = self.valid_grid_mask(ds)

            for config in configs:
                series = loaded_series[config.name]
                source_path = self.resolve_path(config.path)

                for lag in config.normalized_lags():
                    var_name = self.variable_name(config.name, lag)
                    interpolated = self.interpolate_to_dates(series, dates, lag)

                    if var_name in ds:
                        print(f"[{region}] Replacing existing variable: {var_name}")
                        ds = ds.drop_vars(var_name)
                    else:
                        print(f"[{region}] Creating variable: {var_name}")

                    field = self.make_constant_spatial_field(interpolated, ds, mask)
                    field.name = var_name
                    field.attrs.update(
                        {
                            "long_name": f"{config.name} index lagged {lag} weeks",
                            "description": (
                                f"Spatially constant {config.name} field. At model date t, "
                                f"the value equals linearly interpolated {config.name}(t - "
                                f"{lag} weeks). Cells where {self.mask_var} is NaN for all "
                                "times are set to NaN."
                            ),
                            "lag_weeks": float(lag),
                            "source_file": str(source_path),
                            "source_format": config.file_format,
                            "mask_variable": self.mask_var,
                            "units": config.units,
                        }
                    )
                    ds[var_name] = field
                    ds[var_name].encoding.update(
                        {
                            "dtype": "float32",
                            "_FillValue": np.float32(np.nan),
                            "zlib": True,
                            "complevel": 4,
                        }
                    )

            if tmp_path.exists():
                tmp_path.unlink()
            print(f"[{region}] Writing temporary file: {tmp_path}")
            ds.to_netcdf(tmp_path)
        finally:
            ds.close()

        print(f"[{region}] Replacing original file in place")
        os.replace(tmp_path, path)
        print(f"[{region}] Done")

    def run(
        self,
        configs: Sequence[TeleconnectionConfig],
        regions: Sequence[str] | None = None,
    ) -> None:
        if not configs:
            raise ValueError("At least one teleconnection configuration is required.")

        names = [config.name for config in configs]
        if len(names) != len(set(names)):
            raise ValueError(f"Teleconnection names must be unique; got {names}.")

        regions_to_run = tuple(regions) if regions is not None else tuple(self.regions)
        loaded_series: dict[str, pd.Series] = {}

        print("=" * 72)
        print("Teleconnection concatenation")
        print("=" * 72)
        for config in configs:
            series = self.read_teleconnection(config)
            loaded_series[config.name] = series
            print(
                f"{config.name}: {self.resolve_path(config.path)} | "
                f"format={config.file_format} | lags={config.normalized_lags()} | "
                f"range={series.index.min().date()} to {series.index.max().date()}"
            )

        print(f"Regions: {regions_to_run}")
        print(f"Mask variable: {self.mask_var}")

        for region in regions_to_run:
            self.add_all_to_region(region, configs, loaded_series)


if __name__ == "__main__":
    PROJECT_ROOT = DATA_ROOT

    # Each index can have a different lag list. The script automatically adds
    # a 0-week version even if 0 is not listed here.
    TELECONNECTIONS = (
        TeleconnectionConfig(
            name="NINO34",
            path="teleconnections/nina34.anom.csv",
            file_format="date_value",
            lag_weeks=(13,),
            units="degrees C anomaly",
        ),
        TeleconnectionConfig(
            name="AMO",
            path="teleconnections/csu_amo.csv",
            file_format="year_month_csv",
            lag_weeks=(),  # Add chosen AMO lag(s) after EDA, e.g. (8, 26)
            units="standardized index value",
        ),
        TeleconnectionConfig(
            name="PDO",
            path="teleconnections/ersst_pdo.txt",
            file_format="year_month_whitespace",
            lag_weeks=(),  # Add chosen PDO lag(s) after EDA, e.g. (13,)
            units="index value",
            missing_values=(-9999.0, -99.99, 99.99),
        ),
    )

    REGIONS = (
        "test",
        # "san_joaquin",
        # "white_yampa",
        # "rio_grande_elephant_butte",
        # "smoky_hill",
        # "puget_sound",
    )

    concatenator = TeleconnectionConcatenator(
        project_root=PROJECT_ROOT,
        regions=REGIONS,
        filename_template=(
            "regions/{region}/processed/"
            "{region}_weekly_19791007_20221002.nc"
        ),
        mask_var="PREC_ACC_NC",
    )

    concatenator.run(
        configs=TELECONNECTIONS,
        regions=REGIONS,
    )
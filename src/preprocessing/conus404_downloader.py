from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import intake
import xarray as xr
import metpy
import metpy.calc
import cartopy.crs as ccrs
import yaml
import numpy as np
from pyet.combination import pm_fao56
import xclim.indices as xi

from src.paths import DATA_ROOT



@dataclass(frozen=True)
class BBox:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


class CONUS404RegionDownloader:
    """
    Downloads CONUS404 from the HYTEST intake catalog, subsets a rectangular lat/lon bbox,
    computes SPEC_HUM (optional), resamples to weekly, and saves region-wise NetCDFs.
    """

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.cfg = self._load_yaml(self.config_path)

        # basic validation / convenience
        self.catalog_url = self.cfg["catalog_url"]
        self.catalog_key = self.cfg["catalog_key"]
        self.dataset_key = self.cfg["dataset_key"]

        out = self.cfg["output"]
        self.base_dir = Path(out["base_dir"])
        if not self.base_dir.is_absolute():
            self.base_dir = DATA_ROOT / self.base_dir
        self.subdir = out.get("subdir", "raw")
        self.filename_template = out.get(
            "filename_template", "{region_key}_weekly.nc"
        )

        proc = self.cfg["processing"]
        self.weekly_rule = proc.get("weekly_rule", "W")
        self.sum_vars = list(proc["sum_vars"])
        self.mean_vars = list(proc["mean_vars"])
        self.static_vars = list(proc["static_vars"])
        self.compute_spec_hum = bool(proc.get("compute_spec_hum", True))
        self.drop_dims = list(proc.get("drop_dims", []))
        self.drop_vars = list(proc.get("drop_vars", []))

        tcfg = self.cfg.get("time", {})
        self.time_start = tcfg.get("start", None)
        self.time_end = tcfg.get("end", None)

        self._ds_full: Optional[xr.Dataset] = None

    @staticmethod
    def _load_yaml(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def load_full_dataset(self) -> xr.Dataset:
        """
        Loads CONUS404 once. Kept as a method so you can cache ds_full across multiple regions.
        """
        if self._ds_full is not None:
            return self._ds_full
        print("Loading full CONUS404 dataset from HYTEST catalog...")
        hytest_cat = intake.open_catalog(self.catalog_url)
        cat = hytest_cat[self.catalog_key]
        ds = cat[self.dataset_key].to_dask().metpy.parse_cf()
        
        # Optional time slice at source-level (cheaper than after subset)
        if self.time_start or self.time_end:
            ds = ds.sel(time=slice(self.time_start, self.time_end))

        self._ds_full = ds
        print(f"Full dataset loaded with shape {ds.dims} and vars {list(ds.data_vars)}")
        return ds

    def _bbox_to_xy_slices(self, ds: xr.Dataset, var_for_crs: str, bbox: BBox):
        """
        Convert lat/lon bbox to model x/y slices using Lambert Conformal projection in dataset.
        """
        crs = ds[var_for_crs].metpy.cartopy_crs
        x_min, y_min = crs.transform_point(bbox.lon_min, bbox.lat_min, src_crs=ccrs.PlateCarree())
        x_max, y_max = crs.transform_point(bbox.lon_max, bbox.lat_max, src_crs=ccrs.PlateCarree())

        # Ensure ordering: slice expects start->stop in coordinate order.
        x0, x1 = (x_min, x_max) if x_min <= x_max else (x_max, x_min)
        y0, y1 = (y_min, y_max) if y_min <= y_max else (y_max, y_min)

        return slice(x0, x1), slice(y0, y1)

    def _subset_region(self, ds_full: xr.Dataset, bbox: BBox | None = None, huc6_mask_path: str | None = None) -> xr.Dataset:             
        print(f"  Subsetting bbox: lat [{bbox.lat_min}, {bbox.lat_max}], lon [{bbox.lon_min}, {bbox.lon_max}]")
        x_slice, y_slice = self._bbox_to_xy_slices(ds_full, "PREC_ACC_NC", bbox)
        ds_region = ds_full.sel(x=x_slice, y=y_slice)
        
        if huc6_mask_path is not None:
            print(f"  Subsetting with HUC6 mask: {huc6_mask_path}")
            mask_path = Path(huc6_mask_path)
            if not mask_path.is_absolute():
                mask_path = DATA_ROOT / mask_path
            huc6_mask = xr.open_dataset(mask_path)
            ds_region = ds_region.where(huc6_mask["huc6_mask"] == True, drop = True)

        print(f"Region shape after bbox/mask: {ds_region.dims}")

        # Drop staging dims (if present) early to prevent surprises later
        for d in self.drop_dims:
            if d in ds_region.dims:
                ds_region = ds_region.drop_dims(d)

        # SPEC_HUM derived from PSFC + TD2
        if self.compute_spec_hum:
            # metpy calc returns pint-quantified array, dequantify for netcdf
            print("Computing specific humidity from PSFC and TD2...")
            spec_hum = metpy.calc.specific_humidity_from_dewpoint(
                ds_region["PSFC"], ds_region["TD2"]
            )
            ds_region["SPEC_HUM"] = spec_hum.metpy.dequantify()
            print("SPEC_HUM computed and added to dataset")
        ds_region = ds_region.metpy.assign_latitude_longitude(force = True)
        # Clean metpy cruft if present
        ds_region = ds_region.drop_vars(self.drop_vars, errors="ignore")

        return ds_region

    def fao56_pet(self, ds_region: xr.Dataset) -> xr.Dataset:
        # --- wind speed at 2m ---
        # FAO56 standard equation for adjusting wind speed from 10m to 2m
        # u2 = uz * (4.87 / ln(67.8 * z - 5.42)), where z is the height of the wind measurement (10m in this case)
        # Conversion factor ends up being ~0.748 at 10m
        ws10 = np.hypot(ds_region["U10"], ds_region["V10"])
        ws2 = ws10 * (4.87 / np.log(67.8 * 10.0 - 5.42))
        

        # --- net radiation (MJ/m2/day) ---
        Rs = ds_region["ACSWDNB"] / 1e6
        LW_up = ds_region["ACLWUPB"] / 1e6
        LW_down = ds_region["ACLWDNB"] / 1e6

        albedo = 0.23
        Rns = (1 - albedo) * Rs
        Rnl = (LW_up - LW_down)
        rn = Rns - Rnl  # MJ/m2/day

        # --- temperature / humidity ---
        tmean_c = ds_region["T2"] - 273.15
        tdew_c  = ds_region["TD2"] - 273.15

        # RH as percent (0-100)
        rh = metpy.calc.relative_humidity_from_dewpoint(
            temperature=ds_region["T2"], dewpoint=ds_region["TD2"]
        ).metpy.dequantify()
        rh_pct = 100.0 * rh

        # VPD in kPa
        # Actual vapor pressure is saturation vapor pressure at dewpoint.
        es = metpy.calc.saturation_vapor_pressure(ds_region["T2"])
        ea = metpy.calc.saturation_vapor_pressure(ds_region["TD2"])

        vpd = (es - ea).metpy.convert_units("kPa").metpy.dequantify()

        # Guard against tiny negative values from numerical precision or bad inputs
        vpd = vpd.clip(min=0)


        lat = ds_region["latitude"]
        elev = ds_region["HGT"]

        # --- PET (mm/day) ---
        pet = pm_fao56(
            tmean=tmean_c,
            wind=ws2,
            rn=rn,
            rh=rh_pct,
            lat=lat,
            elevation=elev,
        )

        ds_region = ds_region.assign(PET=pet)

        ds_region["PET"].attrs.update({"long_name": "FAO56 Penman-Monteith PET", "units": "mm"})
        
        ds_region = ds_region.assign(WIND_2M=ws2)
        ds_region["WIND_2M"].attrs.update({"long_name": "Wind speed at 2m", "units": "m/s"})
        
        ds_region["NET_RADIATION"] = rn
        ds_region["NET_RADIATION"].attrs.update({"long_name": "Net radiation", "units": "MJ/m2/day"})
        
        ds_region["REL_HUM"] = rh_pct
        ds_region["REL_HUM"].attrs.update({"long_name": "Relative Humidity", "units": "%"})
        
        ds_region["VPD"] = vpd
        ds_region["VPD"].attrs.update({
            "long_name": "Vapor pressure deficit",
            "description": (
                "Saturation vapor pressure at 2 m air temperature minus "
                "actual vapor pressure estimated as saturation vapor pressure "
                "at 2 m dewpoint temperature"
            ),
            "units": "kPa",
        })
        
        return ds_region

    def soil_moisture_vars(self, ds_region: xr.Dataset) -> xr.Dataset:
        """
        Add one derived soil moisture predictor from CONUS404 SMOIS.

        SMOIS_TOP_1M:
            Thickness-weighted average of the top 1 m of soil moisture,
            using Noah/WRF soil layers 0, 1, and 2.

            Approximate layer thicknesses:

                layer 0: 0.1 m
                layer 1: 0.3 m
                layer 2: 0.6 m
                layer 3: 1.0 m, not used

            Therefore SMOIS_TOP_1M uses weights [0.1, 0.3, 0.6].

        Notes
        -----
        SMOIS is volumetric soil moisture [m3/m3], so layer aggregation
        should be thickness-weighted rather than summed directly.
        """
        smois = ds_region["SMOIS"]

        # Select top 1 m: layers 0, 1, and 2
        smois_top = smois.isel(soil_layers_stag=slice(0, 3))

        weights = xr.DataArray(
            [0.1, 0.3, 0.6],
            dims=["soil_layers_stag"],
            coords={
                "soil_layers_stag": smois_top.soil_layers_stag
            },
        )

        ds_region["SMOIS_TOP_1M"] = (
            (smois_top * weights).sum("soil_layers_stag", skipna=False)
            / weights.sum("soil_layers_stag")
        )

        # Preserve land/valid-data mask based on surface-layer SMOIS
        ds_region["SMOIS_TOP_1M"] = ds_region["SMOIS_TOP_1M"].where(
            smois.isel(soil_layers_stag=0).notnull()
        )

        ds_region["SMOIS_TOP_1M"].attrs.update(
            {
                "long_name": "Top 1 m thickness-weighted volumetric soil moisture",
                "units": "m3 m-3",
            }
        )

        return ds_region
    
    def _weekly_aggregate(self, ds_region: xr.Dataset) -> xr.Dataset:
        ds_sum  = ds_region[self.sum_vars].resample(time=self.weekly_rule).sum(skipna=False)
        ds_mean = ds_region[self.mean_vars].resample(time=self.weekly_rule).mean()
        ds_weekly = xr.merge([ds_sum, ds_mean])

        ds_weekly = xr.merge([ds_weekly, ds_region[self.static_vars]])
        return ds_weekly


    def _output_path(self, region_key: str, ds_weekly: xr.Dataset) -> Path:
        # Optional start/end from data time coordinate
        start = str(ds_weekly["time"].dt.strftime("%Y%m%d").values[0]) if "time" in ds_weekly else "NA"
        end = str(ds_weekly["time"].dt.strftime("%Y%m%d").values[-1]) if "time" in ds_weekly else "NA"

        fname = self.filename_template.format(region_key=region_key, start=start, end=end)
        out_dir = self.base_dir / region_key / self.subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / fname
    def process_region(self, region_key: str, *, ds_full: xr.Dataset) -> Path:
        print(f"\n--- Processing region: {region_key} ---")
        region_cfg = self.cfg["regions"][region_key]
        bbox = BBox(**region_cfg["bbox"])
        
        if "huc6_mask_path" in region_cfg:
            ds_region = self._subset_region(ds_full, bbox = bbox, huc6_mask_path=region_cfg["huc6_mask_path"])
        else:
            ds_region = self._subset_region(ds_full, bbox = bbox)


        print("Calculating FAO56 PET...")
        ds_region = self.fao56_pet(ds_region)
        print("Calculating derived soil moisture variables...")
        ds_region = self.soil_moisture_vars(ds_region)
        needed = self.sum_vars + self.mean_vars + self.static_vars
        ds_region = ds_region[needed]
        
        print("Aggregating to weekly...")
        ds_weekly = self._weekly_aggregate(ds_region)
        
        out_path = self._output_path(region_key, ds_weekly)
        print(f"  Saving to: {out_path}")
        ds_weekly.to_netcdf(out_path)
        print(f"✓ Region complete: {out_path}\n")
        return out_path

    def process_all_regions(self) -> Dict[str, Path]:
        ds_full = self.load_full_dataset()
        outputs: Dict[str, Path] = {}
        for region_key in self.cfg["regions"].keys():
            outputs[region_key] = self.process_region(region_key, ds_full=ds_full)
        return outputs

import numpy as np
import xarray as xr
import geopandas as gpd
import rasterio
from rasterio import features
import rioxarray 
import os

from src.paths import DATA_ROOT
import intake
from pyproj import CRS

import pygeohydro as gh
from pynhd import WaterData


class HUC6RegionDownloader:
    def __init__(self, huc6_id: str):
        self.huc6_id = huc6_id

    def download(self) -> gpd.GeoDataFrame:
        watershed = gh.WBD("huc6").byids("huc6", self.huc6_id)
        return watershed.to_crs("EPSG:4326")


def _affine_from_1d_xy(x: np.ndarray, y: np.ndarray) -> rasterio.Affine:
    x = np.asarray(x)
    y = np.asarray(y)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    xsize = abs(dx)
    ysize = abs(dy)
    west = float(x.min() - xsize / 2.0)
    north = float(y.max() + ysize / 2.0)

    return rasterio.transform.from_origin(west, north, xsize, ysize)


def _get_conus404_ds_grid(dataset: str = "conus404-daily-osn") -> xr.Dataset:
    hytest_cat = intake.open_catalog(
        "https://raw.githubusercontent.com/hytest-org/hytest/main/dataset_catalog/hytest_intake_catalog.yml"
    )
    cat = hytest_cat["conus404-catalog"]
    ds = cat[dataset].to_dask()
    return ds


def _extract_crs(ds: xr.Dataset) -> CRS:
    """
    Try several common CF / rioxarray patterns used in gridded datasets.
    """
    # If rioxarray already found it, take it
    try:
        if ds.rio.crs is not None:
            return ds.rio.crs
    except Exception:
        pass

    # Common variable names for CF grid mapping
    for vname in ("crs", "spatial_ref", "lambert_conformal_conic"):
        if vname in ds.variables:
            attrs = ds[vname].attrs
            try:
                return CRS.from_cf(attrs)
            except Exception:
                # Sometimes WKT is stored instead
                wkt = attrs.get("crs_wkt") or attrs.get("spatial_ref")
                if wkt:
                    return CRS.from_wkt(wkt)

    # Sometimes a data variable points to grid_mapping var by name
    # (pick first data_var that has grid_mapping attr)
    for dv in ds.data_vars:
        gm = ds[dv].attrs.get("grid_mapping")
        if gm and gm in ds.variables:
            try:
                return CRS.from_cf(ds[gm].attrs)
            except Exception:
                wkt = ds[gm].attrs.get("crs_wkt") or ds[gm].attrs.get("spatial_ref")
                if wkt:
                    return CRS.from_wkt(wkt)

    raise ValueError(
        "Could not extract CRS from dataset. "
        "Inspect ds.variables and look for a grid-mapping variable (crs/spatial_ref/lambert_conformal_conic)."
    )


def make_huc6_mask_for_conus404(
    huc6_id: str,
    out_nc_path: str,
    *,
    dataset: str = "conus404-daily-osn",
    x_name: str = "x",
    y_name: str = "y",
    all_touched: bool = False,
) -> xr.Dataset:
    # 1) Load CONUS404 grid
    ds_grid = _get_conus404_ds_grid(dataset=dataset)
    ds_grid = ds_grid.rio.set_spatial_dims(x_dim=x_name, y_dim=y_name, inplace=False)

    crs = _extract_crs(ds_grid)
    ds_grid = ds_grid.rio.write_crs(crs, inplace=False)

    x = ds_grid[x_name].values
    y = ds_grid[y_name].values

    # 2) Download polygon and project to CONUS404 CRS
    huc = HUC6RegionDownloader(huc6_id).download()
    huc_lcc = huc.to_crs(crs)

    # 3) Rasterize
    transform = _affine_from_1d_xy(x, y)
    out_shape = (len(y), len(x))

    geom = huc_lcc.geometry.iloc[0]
    mask_2d = features.rasterize(
        [(geom, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=all_touched,
    )

    mask_2d = np.flipud(mask_2d)

    # 4) Save to netcdf
    mask = xr.DataArray(
        mask_2d,
        dims=(y_name, x_name),
        coords={y_name: ds_grid[y_name], x_name: ds_grid[x_name]},
        name="huc6_mask",
        attrs={
            "description": "HUC6 basin mask on CONUS404 Lambert Conformal Conic grid",
            "huc6_id": huc6_id,
            "values": "1=in basin, 0=out of basin",
        },
    )

    mask_ds = mask.to_dataset()
    mask_ds = mask_ds.rio.write_crs(crs, inplace=False)

    encoding = {"huc6_mask": {"zlib": True, "complevel": 4}}
    os.makedirs(os.path.dirname(out_nc_path), exist_ok=True)
    mask_ds.to_netcdf(out_nc_path, encoding=encoding)
    return mask_ds

if __name__ == "__main__":
    make_huc6_mask_for_conus404("140500", str(DATA_ROOT / "huc6_nc_files" / "huc6_140500_white-yampa_conus404_mask.nc"))
    make_huc6_mask_for_conus404("180400", str(DATA_ROOT / "huc6_nc_files" / "huc6_180400_san-joaquin_conus404_mask.nc"))
    make_huc6_mask_for_conus404("130202", str(DATA_ROOT / "huc6_nc_files" / "huc6_130202_rio-grande-elephant-butte_conus404_mask.nc"))
    make_huc6_mask_for_conus404("102600", str(DATA_ROOT / "huc6_nc_files" / "huc6_102600_smoky-hill_conus404_mask.nc"))
    make_huc6_mask_for_conus404("171100", str(DATA_ROOT / "huc6_nc_files" / "huc6_171100_puget-sound_conus404_mask.nc"))
    

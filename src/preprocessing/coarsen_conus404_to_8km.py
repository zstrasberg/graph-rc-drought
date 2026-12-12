#!/usr/bin/env python3
"""
Coarsen selected regional CONUS404 NetCDF files from 4 km to 8 km.

Save this file as:
    src/preprocessing/coarsen_conus404_to_8km.py

Examples
--------
Process one region:
    python src/preprocessing/coarsen_conus404_to_8km.py san_joaquin

Process several regions:
    python src/preprocessing/coarsen_conus404_to_8km.py \
        san_joaquin puget_sound white_yampa

Process all five standard regions:
    python src/preprocessing/coarsen_conus404_to_8km.py all
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from src.paths import DATA_ROOT


REGIONS = (
    "san_joaquin",
    "rio_grande_elephant_butte",
    "smoky_hill",
    "puget_sound",
    "white_yampa",
)

SPATIAL_DIMS = ("y", "x")

MASK_TIE_VALUES = {
    "LANDMASK": 1.0,
    "LAKEMASK": 0.0,
}

INPUT_FILENAME_TEMPLATE = "{region}_weekly_19791007_20241006.nc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Coarsen selected regional CONUS404 NetCDF files from 4 km to "
            "8 km using non-overlapping 2x2 blocks."
        )
    )
    parser.add_argument(
        "regions",
        nargs="+",
        choices=(*REGIONS, "all"),
        help="One or more region names, or 'all'.",
    )
    parser.add_argument(
        "--suffix",
        default="_8km",
        help="Suffix inserted before .nc (default: _8km).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files that already exist.",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=4,
        choices=range(0, 10),
        metavar="0-9",
        help="NetCDF4 zlib compression level (default: 4).",
    )
    parser.add_argument(
        "--time-chunk",
        type=int,
        default=52,
        help="Output chunk size along time (default: 52).",
    )
    parser.add_argument(
        "--engine",
        default="netcdf4",
        choices=("netcdf4", "h5netcdf"),
        help="NetCDF writing engine (default: netcdf4).",
    )
    return parser.parse_args()


def resolve_regions(requested: list[str]) -> list[str]:
    if "all" in requested:
        return list(REGIONS)

    # Preserve user order while removing duplicates.
    return list(dict.fromkeys(requested))


def input_path_for(data_root: Path, region: str) -> Path:
    return (
        data_root
        / "regions"
        / region
        / "processed"
        / INPUT_FILENAME_TEMPLATE.format(region=region)
    )


def output_path_for(input_path: Path, suffix: str) -> Path:
    return input_path.with_name(
        f"{input_path.stem}{suffix}{input_path.suffix}"
    )


def trim_to_even(ds: xr.Dataset) -> xr.Dataset:
    """Trim the final x and/or y cell when a dimension has odd length."""
    indexers: dict[str, slice] = {}

    for dim in SPATIAL_DIMS:
        size = ds.sizes[dim]
        if size % 2:
            warnings.warn(
                f"Dimension {dim!r} has odd length {size}; trimming its final "
                f"cell before 2x2 coarsening.",
                stacklevel=2,
            )
            indexers[dim] = slice(0, size - 1)

    return ds.isel(indexers) if indexers else ds


def preserve_float_dtype(
    result: xr.DataArray,
    source: xr.DataArray,
) -> xr.DataArray:
    if np.issubdtype(source.dtype, np.floating):
        result = result.astype(source.dtype)
    return result


def coarsen_mean(da: xr.DataArray) -> xr.DataArray:
    """Mean-coarsen every spatial dimension present in the DataArray."""
    windows = {dim: 2 for dim in SPATIAL_DIMS if dim in da.dims}

    if not windows:
        return da.copy(deep=False)

    result = da.coarsen(windows, boundary="exact").mean(skipna=True)
    result = preserve_float_dtype(result, da)
    result.attrs = da.attrs.copy()
    return result


def coarsen_binary_mask(
    da: xr.DataArray,
    tie_value: float,
) -> xr.DataArray:
    """
    Coarsen a binary mask using majority rule over each 2x2 block.

    NaNs are excluded from the vote. An entirely missing block remains NaN.
    """
    if not all(dim in da.dims for dim in SPATIAL_DIMS):
        raise ValueError(
            f"{da.name} must contain both {SPATIAL_DIMS}; found {da.dims}."
        )

    windows = {"y": 2, "x": 2}

    valid = da.notnull()
    ones = (da == 1).where(valid, False)

    valid_count = valid.coarsen(windows, boundary="exact").sum()
    one_count = ones.coarsen(windows, boundary="exact").sum()
    half = valid_count / 2.0

    result = xr.where(
        valid_count == 0,
        np.nan,
        xr.where(
            one_count > half,
            1.0,
            xr.where(one_count < half, 0.0, tie_value),
        ),
    )

    result = result.transpose(*da.dims)
    result = preserve_float_dtype(result, da)
    result.name = da.name
    result.attrs = da.attrs.copy()
    return result


def coarsen_dataset(
    ds: xr.Dataset,
    source_name: str,
) -> xr.Dataset:
    missing_dims = [dim for dim in SPATIAL_DIMS if dim not in ds.dims]
    if missing_dims:
        raise ValueError(
            f"Dataset is missing spatial dimensions {missing_dims}. "
            f"Available dimensions: {dict(ds.sizes)}"
        )

    source_shape = (ds.sizes["y"], ds.sizes["x"])
    ds_even = trim_to_even(ds)

    output_coords: dict[str, xr.DataArray] = {}
    for name, coord in ds_even.coords.items():
        output_coords[name] = coarsen_mean(coord)

    out = xr.Dataset(coords=output_coords, attrs=ds.attrs.copy())

    for name, da in ds_even.data_vars.items():
        if name in MASK_TIE_VALUES:
            result = coarsen_binary_mask(
                da,
                tie_value=MASK_TIE_VALUES[name],
            )
        else:
            result = coarsen_mean(da)

        out[name] = result

    out = out.set_coords(
        [name for name in ds.coords if name in out.variables]
    )

    out.attrs["DX"] = 8000.0
    out.attrs["DY"] = 8000.0
    out.attrs["spatial_resolution_m"] = 8000
    out.attrs["source_spatial_resolution_m"] = 4000
    out.attrs["spatial_coarsening_factor"] = 2
    out.attrs["spatial_coarsening_method"] = (
        "Non-overlapping 2x2 arithmetic mean for continuous fields; "
        "LANDMASK majority rule with ties set to 1; "
        "LAKEMASK majority rule with ties set to 0"
    )
    out.attrs["source_file"] = source_name
    out.attrs["source_spatial_shape"] = (
        f"y={source_shape[0]}, x={source_shape[1]}"
    )
    out.attrs["output_spatial_shape"] = (
        f"y={out.sizes['y']}, x={out.sizes['x']}"
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    history_entry = (
        f"{timestamp}: spatially coarsened from 4 km to 8 km using "
        "non-overlapping 2x2 blocks"
    )
    old_history = str(ds.attrs.get("history", "")).strip()
    out.attrs["history"] = (
        f"{history_entry}\n{old_history}"
        if old_history
        else history_entry
    )

    return out


def safe_chunksizes(
    da: xr.DataArray,
    time_chunk: int,
) -> tuple[int, ...] | None:
    if da.ndim == 0:
        return None

    chunks: list[int] = []
    for dim in da.dims:
        size = da.sizes[dim]
        if dim == "time":
            chunks.append(min(time_chunk, size))
        else:
            chunks.append(size)

    return tuple(chunks)


def build_encoding(
    source: xr.Dataset,
    output: xr.Dataset,
    compression_level: int,
    time_chunk: int,
) -> dict[str, dict]:
    encoding: dict[str, dict] = {}

    for name, da in output.variables.items():
        source_da = source.variables.get(name)
        variable_encoding: dict = {}

        if source_da is not None:
            if np.issubdtype(source_da.dtype, np.number):
                variable_encoding["dtype"] = source_da.dtype

            fill_value = source_da.encoding.get("_FillValue")
            if fill_value is not None:
                variable_encoding["_FillValue"] = fill_value

        if da.ndim > 0 and np.issubdtype(da.dtype, np.number):
            variable_encoding.update(
                zlib=compression_level > 0,
                complevel=compression_level,
                shuffle=True,
            )

            chunksizes = safe_chunksizes(da, time_chunk)
            if chunksizes is not None:
                variable_encoding["chunksizes"] = chunksizes

        encoding[name] = variable_encoding

    return encoding


def validate_output(
    source: xr.Dataset,
    output: xr.Dataset,
) -> None:
    expected_y = source.sizes["y"] // 2
    expected_x = source.sizes["x"] // 2

    if output.sizes["y"] != expected_y:
        raise RuntimeError(
            f"Expected y={expected_y}; got y={output.sizes['y']}."
        )

    if output.sizes["x"] != expected_x:
        raise RuntimeError(
            f"Expected x={expected_x}; got x={output.sizes['x']}."
        )

    if "time" in source.dims:
        if output.sizes.get("time") != source.sizes["time"]:
            raise RuntimeError("The time dimension changed unexpectedly.")

    missing_variables = sorted(
        set(source.variables) - set(output.variables)
    )
    if missing_variables:
        raise RuntimeError(
            f"Output is missing variables: {missing_variables}"
        )

    for mask_name in MASK_TIE_VALUES:
        if mask_name not in output:
            continue

        mask = output[mask_name]
        invalid = mask.notnull() & ~mask.isin([0, 1])
        if bool(invalid.any().compute()):
            raise RuntimeError(
                f"{mask_name} contains values other than 0, 1, or NaN."
            )


def process_region(
    data_root: Path,
    region: str,
    suffix: str,
    overwrite: bool,
    compression_level: int,
    time_chunk: int,
    engine: str,
) -> None:
    input_path = input_path_for(data_root, region)
    output_path = output_path_for(input_path, suffix)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found for {region}: {input_path}"
        )

    if output_path.exists() and not overwrite:
        print(
            f"SKIP: {output_path} already exists. "
            "Use --overwrite to replace it."
        )
        return

    temporary_path = output_path.with_name(
        f"{output_path.name}.tmp-{os.getpid()}"
    )

    print(f"\nRegion: {region}")
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")

    # Open eagerly without Dask. These regional files are small enough to
    # process directly in memory, and no chunk manager is required.
    #
    # "coordinates" preserves variables referenced by the NetCDF coordinates
    # attributes without asking xarray to decode the missing "crs" grid-mapping
    # variable as a coordinate-system object.
    ds = xr.open_dataset(
        input_path,
        decode_coords="coordinates",
    )

    try:
        print(f"Source dimensions: {dict(ds.sizes)}")

        out = coarsen_dataset(
            ds,
            source_name=input_path.name,
        )
        validate_output(ds, out)

        print(f"Output dimensions: {dict(out.sizes)}")

        encoding = build_encoding(
            source=ds,
            output=out,
            compression_level=compression_level,
            time_chunk=time_chunk,
        )

        out.to_netcdf(
            temporary_path,
            engine=engine,
            format="NETCDF4",
            encoding=encoding,
            unlimited_dims={"time"} if "time" in out.dims else None,
        )

        temporary_path.replace(output_path)
        print("Finished successfully.")

    finally:
        ds.close()

        if "out" in locals():
            out.close()

        if temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    args = parse_args()
    regions = resolve_regions(args.regions)

    print(f"Data root: {DATA_ROOT}")
    print(f"Regions: {', '.join(regions)}")

    failures: list[tuple[str, Exception]] = []

    for region in regions:
        try:
            process_region(
                data_root=DATA_ROOT,
                region=region,
                suffix=args.suffix,
                overwrite=args.overwrite,
                compression_level=args.compression_level,
                time_chunk=args.time_chunk,
                engine=args.engine,
            )
        except Exception as exc:
            failures.append((region, exc))
            print(
                f"ERROR processing {region}: {exc}",
                file=sys.stderr,
            )

    if failures:
        print("\nFailures:", file=sys.stderr)
        for region, exc in failures:
            print(f"  - {region}: {exc}", file=sys.stderr)
        return 1

    print("\nAll selected regions completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/bin/bash

set -euo pipefail

SMOKE_STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SMOKE_STAGE_DIR/../../common_paths.sh"
STAGE_SMOKE_ROOT="$SMOKE_ROOT/preprocessing"
export STAGE_SMOKE_ROOT

# Ensure repository-local imports such as ``from src.paths import ...`` work
# even when a production script is exercised against an isolated smoke tree.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

REGION="san_joaquin"
FULL_4KM="$DATA_ROOT/regions/$REGION/processed/${REGION}_weekly_19791007_20241006.nc"
SMOKE_4KM="$STAGE_SMOKE_ROOT/data/regions/$REGION/processed/${REGION}_weekly_19791007_20241006.nc"
SMOKE_8KM="$STAGE_SMOKE_ROOT/data/regions/$REGION/processed/${REGION}_weekly_19791007_20241006_8km.nc"

cd "$REPO_ROOT"
mkdir -p logs/workflow

# Always start from a clean isolated smoke tree.
rm -rf "$STAGE_SMOKE_ROOT"
mkdir -p "$STAGE_SMOKE_ROOT/data/regions/$REGION/processed"
mkdir -p "$STAGE_SMOKE_ROOT/data/teleconnections"

echo "=== Preprocessing smoke test ==="
echo "Start: $(date)"
echo "Host: $(hostname)"
echo "Repo: $REPO_ROOT"
echo "Smoke root: $STAGE_SMOKE_ROOT"
echo "Region: $REGION"

# -----------------------------------------------------------------------------
# 1. Static/import checks for the two remote-download entry points.
#    Do NOT launch the full archive download during a smoke test.
# -----------------------------------------------------------------------------

echo
echo "=== 1. Download entry-point checks ==="
"$HYTEST_PYTHON" -m py_compile \
    src/preprocessing/huc6_download.py \
    scripts/download_conus404_regions.py

"$HYTEST_PYTHON" - <<'PY'
from pathlib import Path
from src.preprocessing.conus404_downloader import CONUS404RegionDownloader

cfg = Path("src/configs/regions.yaml")
assert cfg.exists(), cfg
_ = CONUS404RegionDownloader(cfg)
print("CONUS404RegionDownloader initialized successfully from regions.yaml")
PY

# -----------------------------------------------------------------------------
# 2. Build a tiny but realistic 4-km input.
#    Keep the full time span so SPEI calibration is meaningful, but retain only
#    an 8x8 window around a valid San Joaquin grid cell.
# -----------------------------------------------------------------------------

echo
echo "=== 2. Create tiny full-history San Joaquin input ==="

"$GRC_PYTHON" - <<PY
from pathlib import Path
import numpy as np
import xarray as xr

src = Path("$FULL_4KM")
dst = Path("$SMOKE_4KM")
assert src.exists(), f"Missing canonical 4-km input: {src}"

ds = xr.open_dataset(src, decode_coords="all")
try:
    if "PREC_ACC_NC" not in ds:
        raise KeyError("PREC_ACC_NC not found in canonical input")
    if "y" not in ds.dims or "x" not in ds.dims:
        raise ValueError(f"Expected y/x dimensions; found {dict(ds.sizes)}")

    # Find one spatial cell with any finite precipitation value over time.
    valid = np.isfinite(ds["PREC_ACC_NC"]).any(dim="time").values
    yy, xx = np.argwhere(valid)[0]

    # Center an 8x8 window on that valid point while staying inside the domain.
    ny, nx = ds.sizes["y"], ds.sizes["x"]
    y0 = max(0, min(int(yy) - 4, ny - 8))
    x0 = max(0, min(int(xx) - 4, nx - 8))
    small = ds.isel(y=slice(y0, y0 + 8), x=slice(x0, x0 + 8)).load()

    dst.parent.mkdir(parents=True, exist_ok=True)
    small.to_netcdf(dst, engine="h5netcdf")
    print(f"Source dimensions: {dict(ds.sizes)}")
    print(f"Selected window: y={y0}:{y0+8}, x={x0}:{x0+8}")
    print(f"Smoke dimensions: {dict(small.sizes)}")
    print(f"Saved: {dst}")
finally:
    ds.close()
PY

# -----------------------------------------------------------------------------
# 3. Coarsen the tiny 4-km input using the actual current production script.
#    Keep the production code unchanged, but override GRAPH_RC_DATA_ROOT only
#    for this command so it operates on the isolated smoke dataset.
# -----------------------------------------------------------------------------
echo
echo "=== 3. 4-km -> 8-km coarsening ==="
GRAPH_RC_DATA_ROOT="$STAGE_SMOKE_ROOT/data" \
PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
"$GRC_PYTHON" src/preprocessing/coarsen_conus404_to_8km.py \
    "$REGION" \
    --engine h5netcdf

test -s "$SMOKE_8KM"

"$GRC_PYTHON" - <<PY
import xarray as xr
p = "$SMOKE_8KM"
ds = xr.open_dataset(p)
try:
    print(f"8-km dimensions: {dict(ds.sizes)}")
    assert ds.sizes["y"] == 4, ds.sizes
    assert ds.sizes["x"] == 4, ds.sizes
    assert ds.sizes["time"] > 1000, ds.sizes
    if "DX" in ds.attrs:
        assert float(ds.attrs["DX"]) == 8000.0, ds.attrs["DX"]
    if "DY" in ds.attrs:
        assert float(ds.attrs["DY"]) == 8000.0, ds.attrs["DY"]
    print("Coarsening validation passed.")
finally:
    ds.close()
PY

# -----------------------------------------------------------------------------
# 4. SPEI calculation using the actual current wrapper, pointed at the isolated
#    smoke data tree. One job is enough because only ~16 coarse cells exist.
# -----------------------------------------------------------------------------
echo
echo "=== 4. SPEI calculation ==="
"$GRC_PYTHON" scripts/calculate_spei_training_data.py \
    --regions "$REGION" \
    --base-dir "$STAGE_SMOKE_ROOT/data/regions" \
    --timescale 13 \
    --n-jobs 1 \
    --recompute-calibs

"$GRC_PYTHON" - <<PY
import xarray as xr
p = "$SMOKE_8KM"
ds = xr.open_dataset(p)
try:
    assert "SPEI3" in ds.data_vars, f"SPEI3 missing; variables={list(ds.data_vars)}"
    n = int(ds["SPEI3"].count())
    assert n > 0, "SPEI3 exists but contains no finite values"
    print(f"SPEI3 validation passed: {n} finite values")
finally:
    ds.close()
PY

# -----------------------------------------------------------------------------
# 5. Teleconnections. Copy only the source index files to the isolated tree,
#    then invoke the same TeleconnectionConcatenator class/configuration for
#    San Joaquin only. This avoids the production wrapper trying all 5 regions.
# -----------------------------------------------------------------------------
echo
echo "=== 5. Teleconnection concatenation ==="
cp "$DATA_ROOT/teleconnections/nina34.anom.csv" "$STAGE_SMOKE_ROOT/data/teleconnections/"
cp "$DATA_ROOT/teleconnections/csu_amo.csv"      "$STAGE_SMOKE_ROOT/data/teleconnections/"
cp "$DATA_ROOT/teleconnections/ersst_pdo.txt"    "$STAGE_SMOKE_ROOT/data/teleconnections/"

"$GRC_PYTHON" - <<PY
from src.preprocessing.concat_teleconnections import (
    TeleconnectionConcatenator,
    TeleconnectionConfig,
)

root = "$STAGE_SMOKE_ROOT"
region = "$REGION"
filename_template = (
    "data/regions/{region}/processed/"
    "{region}_weekly_19791007_20241006_8km.nc"
)

configs = (
    TeleconnectionConfig(
        name="NINO34",
        path="data/teleconnections/nina34.anom.csv",
        file_format="date_value",
        lag_weeks=(13,),
        units="degrees C anomaly",
    ),
    TeleconnectionConfig(
        name="AMO",
        path="data/teleconnections/csu_amo.csv",
        file_format="year_month_csv",
        lag_weeks=(26,),
        units="standardized index value",
    ),
    TeleconnectionConfig(
        name="PDO",
        path="data/teleconnections/ersst_pdo.txt",
        file_format="year_month_whitespace",
        lag_weeks=(26,),
        units="index value",
        missing_values=(-9999.0, -99.99, 99.99),
    ),
)

concatenator = TeleconnectionConcatenator(
    project_root=root,
    regions=(region,),
    filename_template=filename_template,
    mask_var="PREC_ACC_NC",
)
concatenator.run(configs=configs, regions=(region,))
PY

# -----------------------------------------------------------------------------
# 6. Final structural validation.
# -----------------------------------------------------------------------------
echo
echo "=== 6. Final smoke-file validation ==="
"$GRC_PYTHON" - <<PY
import numpy as np
import xarray as xr

p = "$SMOKE_8KM"
required = [
    "PREC_ACC_NC",
    "PET",
    "SPEI3",
    "NINO34_13week",
    "AMO_26week",
    "PDO_26week",
]

ds = xr.open_dataset(p)
try:
    missing = [v for v in required if v not in ds.data_vars]
    if missing:
        raise AssertionError(f"Missing expected variables: {missing}")

    assert ds.sizes["y"] == 4 and ds.sizes["x"] == 4, ds.sizes
    assert ds.sizes["time"] > 1000, ds.sizes

    for v in required:
        count = int(np.isfinite(ds[v].values).sum())
        if count == 0:
            raise AssertionError(f"{v} contains no finite values")
        print(f"{v}: {count} finite values")

    print("FINAL PREPROCESSING SMOKE TEST PASSED")
    print(f"Validated file: {p}")
finally:
    ds.close()
PY

echo
echo "Finished: $(date)"

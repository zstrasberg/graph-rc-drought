#!/bin/bash

set -euo pipefail

SMOKE_STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SMOKE_STAGE_DIR/../../common_paths.sh"
STAGE_SMOKE_ROOT="$SMOKE_ROOT/persistence"
export STAGE_SMOKE_ROOT
REGION="san_joaquin"
INPUT_FILE="$DATA_ROOT/regions/$REGION/processed/${REGION}_weekly_19791007_20241006_8km.nc"

cd "$REPO_ROOT"


mkdir -p logs/workflow
rm -rf "$STAGE_SMOKE_ROOT"
mkdir -p "$STAGE_SMOKE_ROOT"

echo "================================================================================"
echo "04 PERSISTENCE COMPUTATIONAL SMOKE TEST"
echo "================================================================================"
echo "Host: $(hostname)"
echo "Repo: $REPO_ROOT"
echo "Input: $INPUT_FILE"
echo "Output: $STAGE_SMOKE_ROOT"
echo "Start: $(date)"
echo

echo "=== 1. Canonical runner/interface checks ==="
"$GRC_PYTHON" -m py_compile \
    scripts/run_persistence_model.py \
    src/persistence_model/persistence_model.py

"$GRC_PYTHON" scripts/run_persistence_model.py --help >/dev/null
echo "Canonical persistence runner compiled and --help succeeded."
echo

echo "=== 2. Run one real damped + raw persistence case ==="

"$GRC_PYTHON" - <<'PY'
from pathlib import Path
import os

import numpy as np
import pandas as pd
import xarray as xr

from src.persistence_model.persistence_model import AnchorDate, PersistenceModel

data_root = Path(os.environ["DATA_ROOT"])
out_root = Path(os.environ["STAGE_SMOKE_ROOT"])
region = "san_joaquin"
variable = "SPEI3"

input_path = (
    data_root
    / "regions"
    / region
    / "processed"
    / f"{region}_weekly_19791007_20241006_8km.nc"
)

if not input_path.exists():
    raise FileNotFoundError(input_path)

ds = xr.open_dataset(input_path)

try:
    if variable not in ds:
        raise KeyError(f"{variable} missing from {input_path}")

    da = ds[variable]
    spatial_dims = tuple(d for d in da.dims if d != "time")

    print(f"Dataset dimensions: {dict(ds.sizes)}")
    print(f"Spatial dims: {spatial_dims}")

    # One real seasonal anchor and one real 13-week forecast case.
    anchor = AnchorDate("apr01", 4, 1)
    forecast_start = pd.Timestamp("2021-03-28")

    outputs = {}

    for persistence_type in ("damped", "raw"):
        print(f"\n--- {persistence_type.upper()} ---")

        model = PersistenceModel(
            ds=ds,
            varname=variable,
            spatial_dims=spatial_dims,
            max_lag=13,
            buffer_days=14,
            min_samples=10,
            clamp_rho=True,
            normalize_start=None,
            persistence_type=persistence_type,
        )

        model.fit_acfs([anchor])

        out = model.forecast_one_from_start(
            forecast_start=forecast_start,
            anchor_label="apr01",
        )
        outputs[persistence_type] = out

        forecast = out["forecast"]
        nrmse = out["nrmse_by_lag"]

        if forecast.sizes.get("lag") != 13:
            raise AssertionError(
                f"{persistence_type}: expected 13 forecast leads (1..13), "
                f"found {forecast.sizes.get('lag')}"
            )

        if not np.array_equal(forecast["lag"].values, np.arange(1, 14)):
            raise AssertionError(
                f"{persistence_type}: lag coordinate is not 1..13; "
                f"found {forecast['lag'].values}"
            )

        if not np.isfinite(nrmse.values).any():
            raise AssertionError(
                f"{persistence_type}: no finite nRMSE values"
            )

        print(f"Requested start: {out['requested_start'].item()}")
        print(f"Matched init:    {out['init_time'].item()}")
        print(
            "nRMSE lags 1-13:",
            np.array2string(
                np.asarray(nrmse.sel(lag=slice(1, 13)).values),
                precision=5,
                separator=", ",
            ),
        )

        # Save compact smoke-test outputs.
        smoke_ds = xr.Dataset(
            {
                "forecast": forecast,
                "observed": out["observed"],
                "nrmse_by_lag": nrmse,
                "rmse_by_lag": out["rmse_by_lag"],
            }
        )
        smoke_path = out_root / f"{region}_{persistence_type}_smoke.nc"
        smoke_ds.to_netcdf(smoke_path)
        smoke_ds.close()
        print(f"Saved: {smoke_path}")

    raw = outputs["raw"]["forecast"]
    damped = outputs["damped"]["forecast"]
    init = outputs["raw"]["init"].drop_vars("time", errors="ignore")

    # Raw persistence must equal the initialization anomaly at every forecast lead.
    init_template = xr.ones_like(raw) * init
    xr.testing.assert_allclose(raw, init_template)
    print("\nRaw-persistence invariance check passed.")

    # Damped and raw should not be numerically identical across leads 1..13.
    diff = np.abs((damped - raw).values)
    finite_diff = diff[np.isfinite(diff)]
    if finite_diff.size == 0:
        raise AssertionError("No finite damped-vs-raw differences available.")
    if not np.any(finite_diff > 1e-12):
        raise AssertionError(
            "Damped and raw persistence are identical at all finite "
            "nonzero-lead values."
        )
    print(
        "Damped-vs-raw distinction check passed; "
        f"max abs difference={finite_diff.max():.6g}"
    )

    # Save a compact comparison table.
    rows = []
    for ptype in ("damped", "raw"):
        vals = outputs[ptype]["nrmse_by_lag"]
        for lag in range(1, 14):
            rows.append(
                {
                    "persistence_type": ptype,
                    "lag": lag,
                    "nrmse": float(vals.sel(lag=lag).values),
                }
            )

    import pandas as pd
    table = pd.DataFrame(rows)
    csv_path = out_root / "san_joaquin_persistence_smoke_nrmse.csv"
    table.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

finally:
    ds.close()

print("\nFINAL PERSISTENCE SMOKE TEST PASSED")
PY

echo
echo "Finished: $(date)"

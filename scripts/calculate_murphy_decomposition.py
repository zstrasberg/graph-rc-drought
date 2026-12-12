from __future__ import annotations

"""
Murphy MSE skill decomposition for GRC ensemble-mean and damped-persistence
SPEI3 hindcasts.

IMPORTANT SCALE CHOICE
----------------------
The formal GRC-vs-persistence comparison is performed in original SPEI3 units:

  * GRC: forecasts_no-norm.nc
  * truth: processed 8-km weekly SPEI3 dataset
  * damped persistence: reconstructed in-memory from the same processed SPEI3
    dataset using the project's PersistenceModel and the exact GRC-aligned
    initialization dates.

This avoids comparing normalized GRC values with raw persistence values and
puts both models on exactly the same physical scale.

For each region x product x lead week, all valid forecast/observation grid-cell
pairs across all hindcast cases are pooled and the Murphy decomposition is
computed:

    MSESS = r^2 - (r - sigma_f/sigma_o)^2
                  - ((mean_f - mean_o)/sigma_o)^2

The decomposition is validated independently against:

    MSESS_direct = 1 - MSE(f,o) / MSE(mean(o),o)

Outputs
-------
results/murphy_decomposition/
    murphy_case_level_spatial_metrics.csv
    murphy_spatial_summary_by_lead.csv
    murphy_pooled_by_lead.csv
    murphy_validation_summary.csv

By default, the main products are:
    ensemble_mean
    damped_persistence

Use --include-seeds to also analyze seed_000, seed_001, ... in physical SPEI3
units as a secondary ensemble diagnostic.
"""

from pathlib import Path
import argparse
import math
import sys

import numpy as np
import pandas as pd
import xarray as xr


REGIONS = [
    "san_joaquin",
    "rio_grande_elephant_butte",
    "puget_sound",
    "white_yampa",
    "smoky_hill",
]

FORECAST_DIM = "forecast_start_date"
TIME_DIM = "time"
VARIABLE = "SPEI3"
VALIDATION_ATOL = 1e-10
EPS = 1e-12
MAX_LAG = 13
BUFFER_DAYS = 14
MIN_SAMPLES = 10

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_ROOT, FINAL_GRC_FORECAST_ROOT, RESULTS_ROOT

DEFAULT_FORECAST_ROOT = FINAL_GRC_FORECAST_ROOT


def import_persistence_model(repo_root: Path):
    """Import the current persistence model, with a fallback for older repo layout."""
    sys.path.insert(0, str(repo_root))
    try:
        from src.persistence_model.persistence_model import AnchorDate, PersistenceModel
        return AnchorDate, PersistenceModel
    except ImportError:
        from src.damped_persistence_model.damped_persistence_model import (
            AnchorDate,
            DampedPersistenceModel,
        )
        return AnchorDate, DampedPersistenceModel


def default_anchors(AnchorDate):
    return [
        AnchorDate("jan01", 1, 1),
        AnchorDate("apr01", 4, 1),
        AnchorDate("jul01", 7, 1),
        AnchorDate("oct01", 10, 1),
    ]


def anchor_from_labeled_start(t: pd.Timestamp) -> str:
    mapping = {1: "jan01", 4: "apr01", 7: "jul01", 10: "oct01"}
    if t.month not in mapping:
        raise ValueError(
            f"Unexpected forecast_start_date month {t.month} for {t.date()}; "
            "expected Jan/Apr/Jul/Oct."
        )
    return mapping[t.month]


def discover_seed_dirs(region_dir: Path, filename: str) -> list[Path]:
    return sorted(
        p for p in region_dir.glob("seed_*")
        if p.is_dir() and (p / filename).exists()
    )


def infer_spatial_dims(da: xr.DataArray) -> tuple[str, str]:
    candidates = [d for d in da.dims if d not in {FORECAST_DIM, TIME_DIM, "lag"}]
    if len(candidates) != 2:
        raise ValueError(f"Expected exactly two spatial dims, found {candidates} in {da.dims}")
    # Preserve the DataArray's spatial order.
    return tuple(candidates)  # type: ignore[return-value]


def murphy_metrics_1d(f: np.ndarray, o: np.ndarray) -> dict:
    f = np.asarray(f, dtype=np.float64).ravel()
    o = np.asarray(o, dtype=np.float64).ravel()
    valid = np.isfinite(f) & np.isfinite(o)
    f = f[valid]
    o = o[valid]
    n = int(valid.sum())

    if n < 3:
        raise ValueError("Need at least 3 paired values for Murphy decomposition.")

    mean_f = float(np.mean(f))
    mean_o = float(np.mean(o))
    sigma_f = float(np.std(f, ddof=0))
    sigma_o = float(np.std(o, ddof=0))

    if sigma_o <= EPS:
        raise ValueError("Observed pooled variance is essentially zero.")
    if sigma_f <= EPS:
        raise ValueError("Forecast pooled variance is essentially zero.")

    r = float(np.corrcoef(f, o)[0, 1])
    amplitude_ratio = sigma_f / sigma_o
    normalized_bias = (mean_f - mean_o) / sigma_o

    correlation_term = r**2
    amplitude_penalty = -((r - amplitude_ratio) ** 2)
    bias_penalty = -(normalized_bias**2)
    msess = correlation_term + amplitude_penalty + bias_penalty

    mse_forecast = float(np.mean((f - o) ** 2))
    mse_climatology = float(np.mean((o - mean_o) ** 2))
    msess_direct = 1.0 - mse_forecast / mse_climatology
    diff = abs(msess - msess_direct)

    if diff > VALIDATION_ATOL:
        raise AssertionError(
            "Murphy identity failed: "
            f"decomp={msess:.15g}, direct={msess_direct:.15g}, diff={diff:.3e}"
        )

    return {
        "n_paired_values": n,
        "mean_forecast": mean_f,
        "mean_observed": mean_o,
        "sigma_forecast": sigma_f,
        "sigma_observed": sigma_o,
        "r": r,
        "r_squared": correlation_term,
        "amplitude_ratio": amplitude_ratio,
        "normalized_bias": normalized_bias,
        "amplitude_penalty": amplitude_penalty,
        "bias_penalty": bias_penalty,
        "msess": msess,
        "msess_direct": msess_direct,
        "mse_forecast": mse_forecast,
        "mse_climatology": mse_climatology,
        "validation_abs_diff": diff,
    }


def spatial_case_metrics(forecast_2d: np.ndarray, observed_2d: np.ndarray) -> dict | None:
    f = np.asarray(forecast_2d, dtype=np.float64).ravel()
    o = np.asarray(observed_2d, dtype=np.float64).ravel()
    valid = np.isfinite(f) & np.isfinite(o)
    f = f[valid]
    o = o[valid]
    n = len(f)
    if n < 3:
        return None

    mean_f = float(np.mean(f))
    mean_o = float(np.mean(o))
    sigma_f = float(np.std(f, ddof=0))
    sigma_o = float(np.std(o, ddof=0))
    r = float(np.corrcoef(f, o)[0, 1]) if sigma_f > EPS and sigma_o > EPS else np.nan
    amp = sigma_f / sigma_o if sigma_o > EPS else np.nan
    bias = (mean_f - mean_o) / sigma_o if sigma_o > EPS else np.nan

    return {
        "n_valid_gridcells": int(n),
        "spatial_r": r,
        "spatial_amplitude_ratio": amp,
        "spatial_normalized_bias": bias,
    }


def load_or_build_ensemble_mean_no_norm(region_dir: Path, variable: str) -> tuple[xr.DataArray, str]:
    saved = region_dir / "ensemble_mean" / "forecasts_no-norm.nc"
    if saved.exists():
        ds = xr.open_dataset(saved)
        try:
            return ds[variable].load(), "saved_ensemble_mean"
        finally:
            ds.close()

    seed_dirs = discover_seed_dirs(region_dir, "forecasts_no-norm.nc")
    if not seed_dirs:
        raise FileNotFoundError(f"No no-norm forecast files found under {region_dir}")
    arrays = []
    datasets = []
    try:
        for p in seed_dirs:
            ds = xr.open_dataset(p / "forecasts_no-norm.nc")
            datasets.append(ds)
            arrays.append(ds[variable])
        aligned = xr.align(*arrays, join="exact")
        ens = xr.concat(aligned, dim="ensemble_member").mean("ensemble_member", skipna=True)
        return ens.load(), "computed_from_seeds"
    finally:
        for ds in datasets:
            ds.close()


def first_valid_time_for_case(case: xr.DataArray, spatial_dims: tuple[str, str]) -> pd.Timestamp:
    finite_any = np.isfinite(case).any(dim=list(spatial_dims))
    idx = np.flatnonzero(finite_any.values)
    if len(idx) == 0:
        raise ValueError("Forecast case contains no finite forecast times.")
    return pd.Timestamp(case[TIME_DIM].values[idx[0]])


def analyze_grc_product(
    *,
    region: str,
    product: str,
    fcst_da: xr.DataArray,
    truth_raw: xr.DataArray,
) -> tuple[list[dict], dict[int, tuple[list[np.ndarray], list[np.ndarray]]], list[dict]]:
    """Analyze a GRC no-norm product against raw processed SPEI3 truth."""
    spatial_dims = infer_spatial_dims(fcst_da)
    case_rows = []
    pooled: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    alignment_rows = []

    labeled_starts = pd.DatetimeIndex(fcst_da[FORECAST_DIM].values)

    for i, labeled_start in enumerate(labeled_starts):
        case = fcst_da.isel({FORECAST_DIM: i})
        finite_any = np.isfinite(case).any(dim=list(spatial_dims))
        valid_indices = np.flatnonzero(finite_any.values)
        if len(valid_indices) < MAX_LAG:
            raise ValueError(
                f"{region} {product} {labeled_start.date()}: only {len(valid_indices)} valid weeks"
            )

        for lead_week, ti in enumerate(valid_indices[:MAX_LAG], start=1):
            valid_time = pd.Timestamp(case[TIME_DIM].values[ti])
            f_map = case.isel({TIME_DIM: ti})
            o_map = truth_raw.sel({TIME_DIM: valid_time}, method="nearest")
            nearest_time = pd.Timestamp(o_map[TIME_DIM].values)
            if abs((nearest_time - valid_time).days) > 3:
                raise ValueError(f"Truth time mismatch: wanted {valid_time}, got {nearest_time}")

            f_map, o_map = xr.align(f_map, o_map, join="inner")
            f = f_map.values.ravel().astype(np.float64)
            o = o_map.values.ravel().astype(np.float64)
            valid = np.isfinite(f) & np.isfinite(o)
            f_valid = f[valid]
            o_valid = o[valid]
            if len(f_valid) < 3:
                continue

            metrics = spatial_case_metrics(f_map.values, o_map.values)
            if metrics:
                case_rows.append({
                    "region": region,
                    "model": product,
                    "forecast_start_date": labeled_start.date().isoformat(),
                    "valid_time": valid_time.date().isoformat(),
                    "lead_week": lead_week,
                    **metrics,
                })

            pooled.setdefault(lead_week, ([], []))
            pooled[lead_week][0].append(f_valid)
            pooled[lead_week][1].append(o_valid)

        first_valid = pd.Timestamp(case[TIME_DIM].values[valid_indices[0]])
        raw_times = pd.DatetimeIndex(truth_raw[TIME_DIM].values)
        idx = raw_times.get_indexer([first_valid])[0]
        if idx <= 0:
            raise ValueError(f"Cannot infer init time before {first_valid}")
        alignment_rows.append({
            "region": region,
            "forecast_start_date": labeled_start.date().isoformat(),
            "first_valid_time": first_valid.date().isoformat(),
            "init_time": raw_times[idx - 1].date().isoformat(),
            "anchor": anchor_from_labeled_start(labeled_start),
        })

    return case_rows, pooled, alignment_rows


def analyze_damped_persistence(
    *,
    region: str,
    model,
    alignment_rows: list[dict],
) -> tuple[list[dict], dict[int, tuple[list[np.ndarray], list[np.ndarray]]]]:
    """Reconstruct exact GRC-aligned damped-persistence forecast maps."""
    case_rows = []
    pooled: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    for row in alignment_rows:
        labeled_start = pd.Timestamp(row["forecast_start_date"])
        init_time = pd.Timestamp(row["init_time"])
        anchor = row["anchor"]
        out = model.forecast_one_from_start(init_time, anchor_label=anchor)
        fcst = out["forecast"]
        obs = out["observed"]
        spatial_dims = tuple(model.spatial_dims)

        for lead in fcst["lag"].values:
            lead_week = int(lead)
            f_map = fcst.sel(lag=lead).transpose(*spatial_dims)
            o_map = obs.sel(lag=lead).transpose(*spatial_dims)
            f_map, o_map = xr.align(f_map, o_map, join="inner")

            f = f_map.values.ravel().astype(np.float64)
            o = o_map.values.ravel().astype(np.float64)
            valid = np.isfinite(f) & np.isfinite(o)
            f_valid = f[valid]
            o_valid = o[valid]
            if len(f_valid) < 3:
                continue

            metrics = spatial_case_metrics(f_map.values, o_map.values)
            if metrics:
                valid_time = pd.Timestamp(fcst["valid_time"].sel(lag=lead).values)
                case_rows.append({
                    "region": region,
                    "model": "damped_persistence",
                    "forecast_start_date": labeled_start.date().isoformat(),
                    "valid_time": valid_time.date().isoformat(),
                    "lead_week": lead_week,
                    **metrics,
                })

            pooled.setdefault(lead_week, ([], []))
            pooled[lead_week][0].append(f_valid)
            pooled[lead_week][1].append(o_valid)

    return case_rows, pooled


def pooled_rows_from_parts(region: str, product: str, pooled: dict) -> list[dict]:
    rows = []
    for lead_week, (f_parts, o_parts) in sorted(pooled.items()):
        metrics = murphy_metrics_1d(np.concatenate(f_parts), np.concatenate(o_parts))
        rows.append({
            "region": region,
            "model": product,
            "lead_week": int(lead_week),
            "n_cases_contributing": len(f_parts),
            **metrics,
        })
    return rows


def summarize_spatial(case_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (region, model, lead), g in case_df.groupby(["region", "model", "lead_week"]):
        row = {
            "region": region,
            "model": model,
            "lead_week": int(lead),
            "n_cases": len(g),
            "mean_n_valid_gridcells": float(g["n_valid_gridcells"].mean()),
        }
        for col in ["spatial_r", "spatial_amplitude_ratio", "spatial_normalized_bias"]:
            vals = g[col].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            row[f"mean_{col}"] = float(vals.mean()) if len(vals) else np.nan
            row[f"std_{col}"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            row[f"se_{col}"] = float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Murphy error decomposition for GRC ensemble mean vs damped persistence."
    )
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "murphy_decomposition")
    parser.add_argument("--regions", nargs="+", default=REGIONS, choices=REGIONS)
    parser.add_argument("--variable", default=VARIABLE)
    parser.add_argument("--include-seeds", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    AnchorDate, PersistenceModel = import_persistence_model(repo_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_case_rows = []
    all_pooled_rows = []
    validation_rows = []

    for region in args.regions:
        print("=" * 72)
        print(f"Region: {region}")
        print("=" * 72)

        region_dir = args.forecast_root / region
        processed_path = (
            DATA_ROOT / "regions" / region / "processed" /
            f"{region}_weekly_19791007_20241006_8km.nc"
        )
        if not processed_path.exists():
            raise FileNotFoundError(f"Missing processed SPEI3 dataset: {processed_path}")

        ds_raw = xr.open_dataset(processed_path)
        try:
            truth_raw = ds_raw[args.variable]

            # Build the deterministic damped-persistence model once per region.
            try:
                pmodel = PersistenceModel(
                    ds=ds_raw,
                    varname=args.variable,
                    spatial_dims=tuple(d for d in truth_raw.dims if d != TIME_DIM),
                    max_lag=MAX_LAG,
                    buffer_days=BUFFER_DAYS,
                    min_samples=MIN_SAMPLES,
                    clamp_rho=True,
                    normalize_start=None,
                    persistence_type="damped",
                )
            except TypeError:
                # Backward-compatible fallback for old DampedPersistenceModel class.
                pmodel = PersistenceModel(
                    ds=ds_raw,
                    varname=args.variable,
                    spatial_dims=tuple(d for d in truth_raw.dims if d != TIME_DIM),
                    max_lag=MAX_LAG,
                    buffer_days=BUFFER_DAYS,
                    min_samples=MIN_SAMPLES,
                    clamp_rho=True,
                    normalize_start=None,
                )
            pmodel.fit_acfs(default_anchors(AnchorDate))

            ensemble_da, ens_source = load_or_build_ensemble_mean_no_norm(region_dir, args.variable)
            print(f"  Analyzing ensemble_mean ({ens_source})...")
            grc_cases, grc_pooled, alignment_rows = analyze_grc_product(
                region=region,
                product="ensemble_mean",
                fcst_da=ensemble_da,
                truth_raw=truth_raw,
            )
            all_case_rows.extend(grc_cases)
            grc_rows = pooled_rows_from_parts(region, "ensemble_mean", grc_pooled)
            all_pooled_rows.extend(grc_rows)
            print(f"    valid forecast-map cases: {len(grc_cases)}")

            print("  Analyzing damped_persistence...")
            dp_cases, dp_pooled = analyze_damped_persistence(
                region=region,
                model=pmodel,
                alignment_rows=alignment_rows,
            )
            all_case_rows.extend(dp_cases)
            dp_rows = pooled_rows_from_parts(region, "damped_persistence", dp_pooled)
            all_pooled_rows.extend(dp_rows)
            print(f"    valid forecast-map cases: {len(dp_cases)}")

            # Optional seed products, also in no-norm SPEI3 units.
            if args.include_seeds:
                for seed_dir in discover_seed_dirs(region_dir, "forecasts_no-norm.nc"):
                    ds_seed = xr.open_dataset(seed_dir / "forecasts_no-norm.nc")
                    try:
                        print(f"  Analyzing {seed_dir.name}...")
                        cases, pooled, _ = analyze_grc_product(
                            region=region,
                            product=seed_dir.name,
                            fcst_da=ds_seed[args.variable],
                            truth_raw=truth_raw,
                        )
                        all_case_rows.extend(cases)
                        all_pooled_rows.extend(
                            pooled_rows_from_parts(region, seed_dir.name, pooled)
                        )
                    finally:
                        ds_seed.close()

            region_rows = [r for r in all_pooled_rows if r["region"] == region]
            max_diff = max(r["validation_abs_diff"] for r in region_rows)
            products = sorted(set(r["model"] for r in region_rows))
            validation_rows.append({
                "region": region,
                "products": ";".join(products),
                "max_abs_pooled_msess_validation_diff": max_diff,
                "validation_tolerance": VALIDATION_ATOL,
                "validation_passed": max_diff <= VALIDATION_ATOL,
            })
            print(
                "  Pooled Murphy identity validation: PASS "
                f"(max |decomp-direct| = {max_diff:.3e})"
            )
        finally:
            ds_raw.close()

    case_df = pd.DataFrame(all_case_rows)
    pooled_df = pd.DataFrame(all_pooled_rows)
    validation_df = pd.DataFrame(validation_rows)
    spatial_summary_df = summarize_spatial(case_df)

    case_path = args.output_dir / "murphy_case_level_spatial_metrics.csv"
    pooled_path = args.output_dir / "murphy_pooled_by_lead.csv"
    spatial_path = args.output_dir / "murphy_spatial_summary_by_lead.csv"
    validation_path = args.output_dir / "murphy_validation_summary.csv"

    case_df.to_csv(case_path, index=False)
    pooled_df.to_csv(pooled_path, index=False)
    spatial_summary_df.to_csv(spatial_path, index=False)
    validation_df.to_csv(validation_path, index=False)

    print("\n" + "=" * 72)
    print("Murphy decomposition complete")
    print("=" * 72)
    print(f"Case-level spatial metrics: {case_path}")
    print(f"Spatial lead summaries:     {spatial_path}")
    print(f"Pooled Murphy by lead:      {pooled_path}")
    print(f"Validation summary:         {validation_path}")
    print("\nInterpretation:")
    print("  r_squared          = correlation/pattern contribution")
    print("  amplitude_penalty  = loss from forecast amplitude mismatch")
    print("  bias_penalty       = loss from mean bias")
    print("  msess              = sum of the three terms")
    print("  amplitude_ratio=1  = forecast variance matches observed variance")
    print("\nMain comparison: ensemble_mean vs damped_persistence.")


if __name__ == "__main__":
    main()

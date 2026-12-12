#!/usr/bin/env python3
"""
Create manuscript Table 3 from SAVED outputs only.

No model is rerun, and the large GRC forecast cube is never scanned.

Authoritative cases
-------------------
The 12 evaluation periods per region come from:
    src/configs/hparam_opt_periods_3mo.csv

Inputs
------
1. Saved ReservoirPy winning-ESN forecasts:
    <esn-root>/<region>/<end-date>/seed_<seed>/forecast_normalized.npz

2. Existing GRC ensemble-error summary:
    <grc-root>/<region>/errors/SPEI3/forecast_summary_by_start_and_lag.nc

   This file already contains ensemble-mean GRC error by forecast start and
   lead. Because the errors were calculated in normalized model space,
   ensemble_mean_RMSE is SPEI3 nRMSE.

3. Canonical damped-persistence nRMSE files:
    <dp-root>/<region>/SPEI3/generic_all_seasons_average/
      generic_<season>_start/
      <region>_SPEI3_generic_<season>_start_nrmse_by_end_date.nc

Metric convention
-----------------
ESN:
    average the 5 saved predictions first, then calculate nRMSE.

GRC:
    use the already-calculated ensemble-mean nRMSE from the saved summary.

For each model:
    regional nRMSE = mean of the 12 x 13 case/lead nRMSE values
    regional nMSE  = mean of nRMSE**2 over the same 12 x 13 values

Then:
    MSESS_DP = 1 - model_nMSE / DP_nMSE

Outputs
-------
results/reservoirpy_baseline/table3/
    table3_case_level.csv
    table3_grc_reservoirpy_comparison.csv
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.paths import (
    FINAL_ESN_FORECAST_ROOT,
    FINAL_GRC_FORECAST_ROOT,
    RESULTS_ROOT,
    result_input_path,
)
REGIONS = (
    "puget_sound",
    "rio_grande_elephant_butte",
    "san_joaquin",
    "smoky_hill",
    "white_yampa",
)
REGION_LABELS = {
    "puget_sound": "Puget Sound",
    "rio_grande_elephant_butte": "Rio Grande-Elephant Butte",
    "san_joaquin": "San Joaquin",
    "smoky_hill": "Smoky Hill",
    "white_yampa": "White-Yampa",
}
VARIABLE = "SPEI3"
N_LAGS = 13
EXPECTED_SEEDS = (5, 6, 7, 8, 9)
SEASON_LABEL = {1: "jan01", 4: "apr01", 7: "jul01", 10: "oct01"}

DEFAULT_PERIODS_CSV = ROOT / "src" / "configs" / "hparam_opt_periods_3mo.csv"
DEFAULT_ESN_ROOT = FINAL_ESN_FORECAST_ROOT
DEFAULT_GRC_ROOT = FINAL_GRC_FORECAST_ROOT
DEFAULT_DP_ROOT = result_input_path("persistence_baselines", "damped")
DEFAULT_OUTPUT_DIR = RESULTS_ROOT / "reservoirpy_baseline" / "table3"

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--periods-csv", type=Path, default=DEFAULT_PERIODS_CSV)
    p.add_argument("--esn-root", type=Path, default=DEFAULT_ESN_ROOT)
    p.add_argument("--grc-root", type=Path, default=DEFAULT_GRC_ROOT)
    p.add_argument("--dp-root", type=Path, default=DEFAULT_DP_ROOT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--max-match-days", type=int, default=14)
    return p.parse_args()

def open_nc(path):
    return xr.open_dataset(path, engine="h5netcdf", cache=False)

def as_dates(values):
    return pd.to_datetime(np.asarray(values)).normalize()

def spatial_nrmse(pred, truth):
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(truth)
    if not valid.any():
        return np.nan
    return float(np.sqrt(np.mean((pred[valid] - truth[valid]) ** 2)))

def load_periods(path):
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"region", "end", "start_month"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")
    df = df[df["region"].isin(REGIONS)].copy()
    df["end"] = pd.to_datetime(df["end"]).dt.strftime("%Y-%m-%d")
    df["start_month"] = df["start_month"].astype(int)
    for region in REGIONS:
        r = df[df["region"] == region]
        if len(r) != 12:
            raise ValueError(f"{region}: expected 12 periods, found {len(r)}")
    return df

def load_esn_case(region, end_date, esn_root):
    case_dir = esn_root / region / end_date
    predictions = []
    truth_ref = dates_ref = variables_ref = None

    for seed in EXPECTED_SEEDS:
        path = case_dir / f"seed_{seed}" / "forecast_normalized.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as z:
            pred = np.asarray(z["predictions"], dtype=float)
            truth = np.asarray(z["truth"], dtype=float)
            dates = as_dates(z["dates"])
            variables = [str(v) for v in z["variables"].tolist()]

        if truth_ref is None:
            truth_ref, dates_ref, variables_ref = truth, dates, variables
        else:
            if truth.shape != truth_ref.shape or pred.shape != predictions[0].shape:
                raise ValueError(f"Shape mismatch in {path}")
            if not np.allclose(truth, truth_ref, equal_nan=True, rtol=0, atol=0):
                raise ValueError(f"Truth mismatch across seeds for {region} {end_date}")
            if not dates.equals(dates_ref):
                raise ValueError(f"Date mismatch across seeds for {region} {end_date}")
            if variables != variables_ref:
                raise ValueError(f"Variable mismatch across seeds for {region} {end_date}")

        predictions.append(pred)

    spei_idx = variables_ref.index(VARIABLE)
    ensemble = np.nanmean(np.stack(predictions, axis=0), axis=0)

    # fit_forecast returns one lead dimension plus node/variable dimensions.
    # Do not assume whether variable is axis 1 or 2; infer it from the
    # configured variable count so saved-output layout changes cannot silently
    # select the wrong data.
    if ensemble.ndim != 3 or truth_ref.ndim != 3:
        raise ValueError(
            f"{region} {end_date}: expected 3-D ESN arrays, got "
            f"predictions={ensemble.shape}, truth={truth_ref.shape}"
        )

    n_vars = len(variables_ref)
    candidate_axes = [ax for ax in (1, 2) if ensemble.shape[ax] == n_vars]
    if len(candidate_axes) != 1:
        raise ValueError(
            f"{region} {end_date}: cannot uniquely infer variable axis from "
            f"shape {ensemble.shape} and n_vars={n_vars}; candidates={candidate_axes}"
        )
    var_axis = candidate_axes[0]

    if truth_ref.shape[var_axis] != n_vars:
        raise ValueError(
            f"{region} {end_date}: truth variable axis does not match predictions"
        )

    if var_axis == 1:
        # [lead, variable, node]
        pred_spei = ensemble[:, spei_idx, :]
        truth_spei = truth_ref[:, spei_idx, :]
    else:
        # [lead, node, variable]
        pred_spei = ensemble[:, :, spei_idx]
        truth_spei = truth_ref[:, :, spei_idx]

    lead_nrmse = np.asarray([
        spatial_nrmse(pred_spei[k], truth_spei[k])
        for k in range(N_LAGS)
    ])

    init_date = (dates_ref[0] - pd.Timedelta(days=7)).normalize()

    return {
        "initialization_date": init_date,
        "first_valid_date": dates_ref[0],
        "last_valid_date": dates_ref[-1],
        "lead_nrmse": lead_nrmse,
    }

def load_grc_summary(region, grc_root):
    path = grc_root / region / "errors" / VARIABLE / "forecast_summary_by_start_and_lag.nc"
    if not path.exists():
        raise FileNotFoundError(path)
    ds = open_nc(path)
    try:
        if "rollout_week" in ds.dims and "lag" not in ds.dims:
            ds = ds.rename({"rollout_week": "lag"})
        if "ensemble_mean_RMSE" not in ds:
            raise KeyError(f"ensemble_mean_RMSE missing from {path}")
        dates = as_dates(ds["forecast_start_date"].values)
        da = ds["ensemble_mean_RMSE"].sel(lag=slice(1, N_LAGS))
        if tuple(da.dims) != ("forecast_start_date", "lag"):
            da = da.transpose("forecast_start_date", "lag")
        values = np.asarray(da.values, dtype=float)
        return {"dates": dates, "values": values}
    finally:
        ds.close()

def select_curve(init_date, dates, values, max_match_days, label):
    diffs = np.abs((dates - init_date).days)
    idx = int(np.argmin(diffs))
    distance = int(diffs[idx])
    if distance > max_match_days:
        raise ValueError(
            f"{label}: {init_date.date()} is {distance} days from nearest saved date {dates[idx].date()}"
        )
    return values[idx, :].astype(float), dates[idx], distance

def load_dp_cache(region, dp_root):
    cache = {}
    for month, season in SEASON_LABEL.items():
        path = (
            dp_root / region / VARIABLE / "generic_all_seasons_average"
            / f"generic_{season}_start"
            / f"{region}_{VARIABLE}_generic_{season}_start_nrmse_by_end_date.nc"
        )
        if not path.exists():
            raise FileNotFoundError(path)
        ds = open_nc(path)
        try:
            var = f"{VARIABLE}_damped_persistence_nRMSE"
            dates = as_dates(ds["init_date"].values)
            da = ds[var].sel(lag=slice(1, N_LAGS))
            if tuple(da.dims) != ("end_date", "lag"):
                da = da.transpose("end_date", "lag")
            cache[month] = {
                "dates": dates,
                "values": np.asarray(da.values, dtype=float),
            }
        finally:
            ds.close()
    return cache

def process_region(region, periods, args):
    rperiods = periods[periods["region"] == region].reset_index(drop=True)
    grc = load_grc_summary(region, args.grc_root)
    dp_cache = load_dp_cache(region, args.dp_root)

    rows = []
    for i, period in rperiods.iterrows():
        end_date = period["end"]
        start_month = int(period["start_month"])
        print(f"[{region}] case {i+1}/12: {end_date}", flush=True)

        esn = load_esn_case(region, end_date, args.esn_root)

        grc_curve, grc_date, grc_days = select_curve(
            esn["initialization_date"], grc["dates"], grc["values"],
            args.max_match_days, f"{region} GRC"
        )

        dp_block = dp_cache[start_month]
        dp_curve, dp_date, dp_days = select_curve(
            esn["initialization_date"], dp_block["dates"], dp_block["values"],
            args.max_match_days, f"{region} DP"
        )

        row = {
            "region": region,
            "region_label": REGION_LABELS[region],
            "optimization_end_date": end_date,
            "start_month": start_month,
            "esn_initialization_date": esn["initialization_date"].date(),
            "first_valid_date": esn["first_valid_date"].date(),
            "last_valid_date": esn["last_valid_date"].date(),
            "matched_grc_start_date": grc_date.date(),
            "grc_match_days": grc_days,
            "matched_dp_init_date": dp_date.date(),
            "dp_match_days": dp_days,
        }

        for k in range(N_LAGS):
            wk = k + 1
            row[f"grc_nrmse_wk{wk:02d}"] = grc_curve[k]
            row[f"esn_nrmse_wk{wk:02d}"] = esn["lead_nrmse"][k]
            row[f"dp_nrmse_wk{wk:02d}"] = dp_curve[k]

        rows.append(row)

    df = pd.DataFrame(rows)
    mats = {}
    for key in ("grc", "esn", "dp"):
        mats[key] = df[
            [f"{key}_nrmse_wk{k:02d}" for k in range(1, N_LAGS + 1)]
        ].to_numpy(dtype=float)

    grc_nrmse = float(np.nanmean(mats["grc"]))
    esn_nrmse = float(np.nanmean(mats["esn"]))
    dp_nrmse = float(np.nanmean(mats["dp"]))

    grc_nmse = float(np.nanmean(mats["grc"] ** 2))
    esn_nmse = float(np.nanmean(mats["esn"] ** 2))
    dp_nmse = float(np.nanmean(mats["dp"] ** 2))

    summary = {
        "Region": REGION_LABELS[region],
        "GRC nRMSE": grc_nrmse,
        "ESN nRMSE": esn_nrmse,
        "DP nRMSE": dp_nrmse,
        "GRC MSESS_DP": 1.0 - grc_nmse / dp_nmse,
        "ESN MSESS_DP": 1.0 - esn_nmse / dp_nmse,
        "GRC mean nMSE": grc_nmse,
        "ESN mean nMSE": esn_nmse,
        "DP mean nMSE": dp_nmse,
        "N cases": 12,
    }
    return rows, summary

def main():
    args = parse_args()
    periods = load_periods(args.periods_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows, summaries = [], []
    for region in REGIONS:
        print("\n" + "=" * 88)
        print(f"Region: {region}")
        print("=" * 88)
        rows, summary = process_region(region, periods, args)
        all_rows.extend(rows)
        summaries.append(summary)

    case_df = pd.DataFrame(all_rows)
    case_path = args.output_dir / "table3_case_level.csv"
    case_df.to_csv(case_path, index=False, float_format="%.8f")

    table_df = pd.DataFrame(summaries)
    mean_cols = [
        "GRC nRMSE", "ESN nRMSE", "DP nRMSE",
        "GRC MSESS_DP", "ESN MSESS_DP",
        "GRC mean nMSE", "ESN mean nMSE", "DP mean nMSE",
    ]
    mean_row = {"Region": "Mean across regions", "N cases": int(table_df["N cases"].sum())}
    for col in mean_cols:
        mean_row[col] = float(table_df[col].mean())

    table_df = pd.concat([table_df, pd.DataFrame([mean_row])], ignore_index=True)

    table_path = args.output_dir / "table3_grc_reservoirpy_comparison.csv"
    table_df.to_csv(table_path, index=False, float_format="%.6f")

    print("\nTABLE 3")
    print(table_df[[
        "Region", "GRC nRMSE", "ESN nRMSE", "DP nRMSE",
        "GRC MSESS_DP", "ESN MSESS_DP"
    ]].to_string(index=False))

    print(f"\nSaved case-level audit: {case_path}")
    print(f"Saved Table 3 CSV:      {table_path}")

if __name__ == "__main__":
    main()



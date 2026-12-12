#!/usr/bin/env python3
"""Region-specific ReservoirPy ESN hyperparameter optimization.

Uses the existing GraphRC DataModule and SpatialIndependentESN unchanged.
Run from any working directory; paths resolve from this script's repository root.

Smoke test:
    python scripts/optimize_reservoirpy.py --region san_joaquin \
        --n-trials 1 --max-dates 1 --seeds 5 --study-name esn_smoke_sj

Full study:
    python scripts/optimize_reservoirpy.py --region san_joaquin \
        --n-trials 100 --seeds 5,6,7,8,9

Resume by repeating the command with the same --study-name and --output-dir.
--n-trials is ADDITIONAL trials, not a total trial count.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import optuna
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.networks.dataloaders_3options import DataModule
from src.reservoirpy_baseline.reservoirpy_esn import ESNConfig, SpatialIndependentESN

REGIONS = ('san_joaquin', 'rio_grande_elephant_butte', 'smoky_hill', 'puget_sound', 'white_yampa')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--region', required=True, choices=REGIONS)
    p.add_argument('--periods-csv', type=Path, default=ROOT / 'src/configs/hparam_opt_periods_3mo.csv')
    p.add_argument('--config', type=Path, default=ROOT / 'src/configs/grc_forecast_config_clim_anom.yaml')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'results/reservoirpy_baseline/optimization')
    p.add_argument('--study-name', default=None)
    p.add_argument('--n-trials', type=int, default=30, help='Number of new trials to run (additional on resume)')
    p.add_argument('--max-dates', type=int, default=None, help='Use first N dates, for testing (default: all 12)')
    p.add_argument('--seeds', default='5,6,7,8,9', help='Comma-separated ESN random seeds')
    p.add_argument('--sampler-seed', type=int, default=42)
    p.add_argument('--warmup', type=int, default=None)
    p.add_argument('--horizon', type=int, default=None)
    p.add_argument('--ridge-n-sample-nodes', type=int, default=125)
    p.add_argument('--ridge-sample-seed', type=int, default=0, help='Original GRC optimizer used 0; final forecast config uses 1')
    p.add_argument('--chunk-nodes', type=int, default=256)
    p.add_argument('--cache-datasets', type=int, default=1,
                   help='Number of date datasets to cache in RAM; 1 minimizes memory, 12 speeds full runs')
    p.add_argument('--fixed-units', type=int, default=None, help='Fix reservoir size instead of optimizing it')
    p.add_argument('--fixed-sr', type=float, default=None)
    p.add_argument('--fixed-lr', type=float, default=None)
    p.add_argument('--fixed-rc-connectivity', type=float, default=None)
    p.add_argument('--fixed-input-connectivity', type=float, default=None)
    p.add_argument('--fixed-input-scaling', type=float, default=None)
    p.add_argument('--fixed-ridge', type=float, default=None)
    p.add_argument('--dry-run', action='store_true', help='Show selected cases; do not load data or train')
    return p.parse_args()


def load_dates(path: Path, region: str) -> list[str]:
    with path.open(newline='', encoding='utf-8') as f:
        dates = [r['end'] for r in csv.DictReader(f) if r['region'] == region]
    if not dates:
        raise ValueError(f'No dates for {region} in {path}')
    if len(dates) != len(set(dates)):
        raise ValueError('Duplicate end dates in period selection')
    return dates


def main():
    a = parse_args()
    if a.n_trials < 1 or (a.max_dates is not None and a.max_dates < 1):
        raise ValueError('n-trials and max-dates must be positive')
    if a.cache_datasets < 0:
        raise ValueError('cache-datasets must be nonnegative')
    seeds = [int(s.strip()) for s in a.seeds.split(',') if s.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Provide at least one distinct seed')
    dates = load_dates(a.periods_csv, a.region)
    if a.max_dates is not None:
        dates = dates[:a.max_dates]
    with a.config.open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    constants = cfg['constants']
    warmup = int(a.warmup if a.warmup is not None else constants['n_warmup_weeks'])
    horizon = int(a.horizon if a.horizon is not None else constants['n_rollout_weeks'])
    var_names = list(constants['var_names'])
    if 'SPEI3' not in var_names:
        raise ValueError('SPEI3 must be in the configured predictor/target list')
    spei_index = var_names.index('SPEI3')
    study_name = a.study_name or f'esn_{a.region}_{len(dates)}dates_{len(seeds)}seeds'
    print(f'Region: {a.region}; study: {study_name}')
    print(f'Dates ({len(dates)}): {dates}')
    print(f'Seeds ({len(seeds)}): {seeds}; trials to add: {a.n_trials}')
    print(f'Warmup: {warmup}; horizon: {horizon}; ridge sample seed: {a.ridge_sample_seed}')
    if a.dry_run:
        print('Dry-run completed; no results written.')
        return

    # Keep the data loader exactly as used by the standalone ReservoirPy runner.
    def _load_one(end_date: str):
        ds = DataModule(
            region=a.region, var_names=var_names,
            start_date=constants['start_date'], end_date=end_date,
            batch_size=32, n_rollout_weeks=horizon,
            use_clim_anom=constants.get('use_clim_anom', False),
            normalization_methods=constants['normalization_methods'],
            default_normalization=constants.get('default_normalization', 'gridcell'),
        ).dataset
        return (ds.X.permute(0, 2, 1).numpy(), ds.Y.permute(0, 2, 1).numpy())

    load_case = lru_cache(maxsize=a.cache_datasets)(_load_one) if a.cache_datasets else _load_one

    def suggest(trial, name, fixed, kind, *params):
        if fixed is not None:
            return fixed
        if kind == 'categorical':
            return trial.suggest_categorical(name, params[0])
        if kind == 'float':
            return trial.suggest_float(name, *params)
        if kind == 'log':
            return trial.suggest_float(name, params[0], params[1], log=True)
        raise RuntimeError(kind)

    def objective(trial: optuna.Trial) -> float:
        start = perf_counter()
        params = dict(
            units=int(suggest(trial, 'units', a.fixed_units, 'categorical', [250, 500, 1000])),
            sr=float(suggest(trial, 'sr', a.fixed_sr, 'float', 0.5, 1.2)),
            lr=float(suggest(trial, 'lr', a.fixed_lr, 'float', 0.1, 1.0)),
            rc_connectivity=float(suggest(trial, 'rc_connectivity', a.fixed_rc_connectivity, 'categorical', [0.05, 0.1, 0.2])),
            input_connectivity=float(suggest(trial, 'input_connectivity', a.fixed_input_connectivity, 'categorical', [0.5, 1.0])),
            input_scaling=float(suggest(trial, 'input_scaling', a.fixed_input_scaling, 'log', 0.05, 2.0)),
            ridge=float(suggest(trial, 'ridge', a.fixed_ridge, 'log', 1e-4, 1e4)),
        )
        score_by_date = {}
        all_scores = []
        for end_date in dates:
            x, y = load_case(end_date)
            date_scores = []
            for seed in seeds:
                conf = ESNConfig(**params, seed=seed, warmup=warmup, horizon=horizon,
                                 ridge_n_sample_nodes=a.ridge_n_sample_nodes,
                                 ridge_sample_seed=a.ridge_sample_seed, chunk_nodes=a.chunk_nodes)
                result = SpatialIndependentESN(conf).fit_forecast(x, y, verbose=False)
                # fit_forecast keys use integer variable indices prior to standalone script remapping.
                score = float(result['metrics']['nrmse_by_var'][spei_index])
                if not np.isfinite(score):
                    raise ValueError(f'Nonfinite SPEI3 nRMSE for {end_date}, seed {seed}')
                date_scores.append(score)
                all_scores.append(score)
            score_by_date[end_date] = float(np.mean(date_scores))
            del x, y
            # Report intermediate score so optuna progress is visible; no pruning
            # by default to avoid privileging the ordering of drought cases.
            trial.report(float(np.mean(all_scores)), step=len(score_by_date))
            print(f'Trial {trial.number} {end_date}: mean SPEI3 nRMSE={score_by_date[end_date]:.5f}', flush=True)
        score_mean = float(np.mean(all_scores))
        trial.set_user_attr('date_mean_spei3_nrmse', score_by_date)
        trial.set_user_attr('elapsed_seconds', float(perf_counter() - start))
        trial.set_user_attr('resolved_hparams', params)
        print(f'Trial {trial.number} complete: mean SPEI3 nRMSE={score_mean:.6f}', flush=True)
        return score_mean

    a.output_dir.mkdir(parents=True, exist_ok=True)
    # Filename identifies a study rather than a date; keep same settings when resuming.
    database = (a.output_dir / f'{study_name}.sqlite3').resolve()
    study = optuna.create_study(
        study_name=study_name, direction='minimize',
        storage=f'sqlite:///{database.as_posix()}', load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=a.sampler_seed),
    )
    signature = {
        'region': a.region, 'dates': dates, 'seeds': seeds,
        'config_file': str(a.config.resolve()), 'variables': var_names,
        'warmup': warmup, 'horizon': horizon,
        'ridge_n_sample_nodes': a.ridge_n_sample_nodes,
        'ridge_sample_seed': a.ridge_sample_seed,
        'fixed': {k: getattr(a, k) for k in vars(a) if k.startswith('fixed_')},
    }
    previous = study.user_attrs.get('experiment_signature')
    if previous is not None and previous != signature:
        raise ValueError('Study name exists with different dates, seeds, or settings. Use a new --study-name.')
    study.set_user_attr('experiment_signature', signature)
    study.optimize(objective, n_trials=a.n_trials, n_jobs=1, gc_after_trial=True)
    if len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))):
        best = study.best_trial
        report = {'study_name': study_name, 'region': a.region,
                  'best_score_spei3_nrmse': best.value, 'best_trial': best.number,
                  'best_params': best.user_attrs.get('resolved_hparams', best.params),
                  'best_date_scores': best.user_attrs.get('date_mean_spei3_nrmse', {}),
                  'experiment': signature,
                  'n_complete_trials': len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))}
        path = a.output_dir / f'{study_name}_best.json'
        path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'Best SPEI3 nRMSE={best.value:.6f}, params={report["best_params"]}')
        print(f'Saved study to {database}; summary to {path}')


if __name__ == '__main__':
    main()

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, Any, List

import optuna
import pandas as pd
import numpy as np
import torch

from src.hparam_opt.experiment_clim_anom import Experiment, ExperimentConfig


class GraphReservoirOptunaOptimizer:
    def __init__(
        self,
        constants: Dict[str, Any],
        end_dates: List[str],
        results_dir: str = "results/experiment1",
        results_csv_name: str = "seed_results.csv",
        study_name: str = "grc_experiment1_tpe",
        storage_url: str | None = None,
    ):
        """
        constants: dict of constant params (region, var_names, start_date, etc.)
        end_dates: list of end_date strings; objective averages across these experiments
        results_dir: folder to write db + csv
        """
        if not end_dates:
            raise ValueError("end_dates must be a non-empty list of end_date strings (e.g., ['20200105','20210103']).")

        self.constants = constants
        self.end_dates = end_dates
        self.use_clim_anom = constants.get("use_clim_anom", False)

        self.results_dir = results_dir
        self.results_csv = os.path.join(results_dir, results_csv_name)
        self.study_name = study_name

        os.makedirs(self.results_dir, exist_ok=True)

        if storage_url:
            self.storage_url = storage_url
        else:
            self.storage_url = f"sqlite:///{os.path.abspath(os.path.join(results_dir, 'optuna.db'))}"

        # temp folder for per-trial CSVs
        self.trials_dir = os.path.join(self.results_dir, "trials")
        os.makedirs(self.trials_dir, exist_ok=True)

    # =====================================================
    #  Helper: run a single (end_date, seed) instance (serial)
    # =====================================================
    def _run_single(
        self,
        *,
        nfet: int,
        alpha: float,
        density: float,
        rho: float,
        ridge_alpha: float,
        seed: int,
        end_date: str,
        trial_datetime: str,
        trial_number: int,
    ):
        """Runs one experiment for one seed + one end_date. Returns (score, result_dict)."""

        # --- Set seeds for reproducibility ---
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(
            f"[Trial {trial_number}] 🚀 end_date={end_date} | seed={seed} | "
            f"nfet={nfet}, alpha={alpha:.3f}, density={density:.3f}, rho={rho:.3f}, ridge_alpha={ridge_alpha:.2e}",
            flush=True,
        )

        cfg = ExperimentConfig(
            region=self.constants["region"],
            var_names=self.constants["var_names"],
            start_date=self.constants["start_date"],
            end_date=end_date,
            nfet=nfet,
            alpha=alpha,
            density=density,
            rho=rho,
            ridge_alpha=ridge_alpha,
            n_rollout_weeks=self.constants.get("n_rollout_weeks", 13),
            n_warmup_weeks=self.constants.get("n_warmup_weeks", 104),
            k_knn=self.constants.get("k_knn", 8),
            device=self.constants.get("device", "cpu"),
            use_clim_anom=self.constants.get("use_clim_anom", False),
            normalization_methods=self.constants.get("normalization_methods", None),
            default_normalization=self.constants.get("default_normalization", "gridcell"),

            # Ridge controls
            ridge_tol=self.constants.get("ridge_tol", 1e-3),
            ridge_max_iter=self.constants.get("ridge_max_iter", 500),
            ridge_lsqr_threshold_gb=self.constants.get("ridge_lsqr_threshold_gb", 25.0),
            ridge_n_sample_nodes=self.constants.get("ridge_n_sample_nodes", None),
            ridge_sample_seed=self.constants.get("ridge_sample_seed", seed),
            # Runtime/memory controls
            predict_train_period=self.constants.get("predict_train_period", False),
        )

        exp = Experiment(cfg)
        gt, full_preds, metrics = exp.run()

        target_var = self.constants.get("target_var", "SPEI3")

        if target_var not in metrics.get("nrmse_by_var", {}):
            raise KeyError(
                f"target_var={target_var!r} not found in metrics['nrmse_by_var']. "
                f"Available variables: {list(metrics.get('nrmse_by_var', {}).keys())}"
            )

        score = float(metrics["nrmse_by_var"][target_var])
        metric_name = f"nrmse_{target_var}"

        print(
            f"[Trial {trial_number}] ✅ end_date={end_date} | seed={seed} | objective={metric_name}={score:.5f}",
            flush=True,
        )
        if "nrmse_by_var" in metrics:
            var_msg = " | ".join(
                f"{var}={val:.4f}"
                for var, val in metrics["nrmse_by_var"].items()
            )
            print(
                f"[Trial {trial_number}] 📊 per-variable nRMSE | {var_msg}",
                flush=True,
            )
        result = {
            "datetime": trial_datetime,
            "trial_number": trial_number,
            "end_date": end_date,
            "seed": seed,
            "metric_name": metric_name,
            "target_var": target_var,
            "score": score,

            # diagnostics
            "nrmse": float(metrics["nrmse"]) if "nrmse" in metrics else np.nan,
            "objective_nrmse": score,

            **{
                f"nrmse_{var}": float(val)
                for var, val in metrics.get("nrmse_by_var", {}).items()
            },

            # hyperparams
            "nfet": nfet,
            "reservoir_alpha": alpha,
            "density": density,
            "rho": rho,
            "ridge_alpha": ridge_alpha,

            # ridge controls
            "ridge_tol": cfg.ridge_tol,
            "ridge_max_iter": cfg.ridge_max_iter,
            "ridge_lsqr_threshold_gb": cfg.ridge_lsqr_threshold_gb,
            "ridge_n_sample_nodes": cfg.ridge_n_sample_nodes,
            "ridge_sample_seed": cfg.ridge_sample_seed,

            # context
            "region": cfg.region,
            "var_names": ",".join(cfg.var_names),
            "start_date": cfg.start_date,
            "n_rollout_weeks": cfg.n_rollout_weeks,
            "n_warmup_weeks": cfg.n_warmup_weeks,
            "k_knn": cfg.k_knn,
            "device": cfg.device,
            "use_clim_anom": cfg.use_clim_anom,
        }

        return score, result

    # =====================================================
    #  Objective Function
    #  Minimizes mean NRMSE averaged across (end_dates × seeds)
    # =====================================================
    def objective(self, trial: optuna.Trial):
        trial_datetime = datetime.now().isoformat()

        # --- Hyperparameters to optimize ---
        nfet = trial.suggest_int("nfet", 2000, 10000, step=500)

        alpha = trial.suggest_float("reservoir_alpha", 0.85, 0.999)
        density = trial.suggest_float("density", 0.05, 0.8)
        rho = trial.suggest_float("rho", 0.90, 1.00)
        ridge_alpha = trial.suggest_float("ridge_alpha", 500, 50000, log=True)        
        seeds: List[int] = self.constants.get("seeds", list(range(5)))

        print("\n==============================")
        print(f"[Optuna Trial {trial.number}] {trial_datetime}")
        print(
            f"Params: nfet={nfet}, alpha={alpha:.3f}, density={density:.3f}, rho={rho:.3f}, ridge_alpha={ridge_alpha:.2e}"
        )
        print(f"Averaging across end_dates={self.end_dates} and seeds={seeds}")
        print("==============================", flush=True)

        score_list: List[float] = []
        rows: List[Dict[str, Any]] = []

        total_steps = len(self.end_dates) * len(seeds)
        step = 0

        # --- Run all (end_date, seed) pairs serially ---
        for end_date in self.end_dates:
            for seed in seeds:
                step += 1
                score, row = self._run_single(
                    nfet=nfet,
                    alpha=alpha,
                    density=density,
                    rho=rho,
                    ridge_alpha=ridge_alpha,
                    seed=seed,
                    end_date=end_date,
                    trial_datetime=trial_datetime,
                    trial_number=trial.number,
                )
                score_list.append(score)
                rows.append(row)

                # report running mean for pruning
                running_mean = float(np.mean(score_list))
                trial.report(running_mean, step=step)

                if trial.should_prune():
                    trial_csv = os.path.join(self.trials_dir, f"trial_{trial.number:06d}.csv")
                    pd.DataFrame(rows).to_csv(trial_csv, index=False)
                    raise optuna.TrialPruned()

        # --- Log all results to CSV ---
        trial_csv = os.path.join(self.trials_dir, f"trial_{trial.number:06d}.csv")
        pd.DataFrame(rows).to_csv(trial_csv, index=False)

        mean_score = float(np.mean(score_list))
        metric_name = self.constants.get("objective_metric_name", f"nrmse_{self.constants.get('target_var', 'SPEI3')}")

        print(
            f"[Trial {trial.number}] ✅ mean {metric_name}={mean_score:.5f}",
            flush=True,
        )

        return mean_score

    # =====================================================
    #  Run the TPE Optimization
    # =====================================================
    def run(self, n_trials: int = 100, n_jobs: int = 1):
        storage = optuna.storages.RDBStorage(
            url=self.storage_url,
            engine_kwargs={"connect_args": {"timeout": 60}},
        )
        
        # Optimize higher ACC if using clim_anom, otherwise optimize lower NRMSE
        direction = "minimize"

        study = optuna.create_study(
            study_name=self.study_name,
            storage=storage,
            sampler=optuna.samplers.TPESampler(multivariate=True, group=True),
            direction=direction,
            load_if_exists=True,
        )

        print("====================================")
        print("🔍 Starting Optuna TPE Optimization (Serial)")
        print(f"📁 results_dir: {os.path.abspath(self.results_dir)}")
        print(f"🗄️  storage: {self.storage_url}")
        print(f"📅 end_dates: {self.end_dates}")
        print("====================================", flush=True)

        study.optimize(self.objective, n_trials=n_trials, n_jobs=n_jobs)

        print("\n====================================")
        print("🏁 Optimization Complete!")
        print(f"Best trial #{study.best_trial.number}: value={study.best_value:.5f}")
        print(f"Best parameters: {study.best_trial.params}")
        print("====================================", flush=True)
        
    def load_top_k_params(self, *, storage_url: str, study_name: str, k: int = 10) -> list[dict]:
        storage = optuna.storages.RDBStorage(url=storage_url, engine_kwargs={"connect_args": {"timeout": 60}})
        study = optuna.load_study(study_name=study_name, storage=storage)
        trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        trials.sort(key=lambda t: t.value)
        return [t.params for t in trials[:k]]

    def evaluate_param_list(self, params_list: list[dict], *, tag: str):
        # no Optuna here: just run _run_single across (end_dates × seeds) for each param set
        out_dir = os.path.join(self.results_dir, tag)
        os.makedirs(out_dir, exist_ok=True)

        for i, p in enumerate(params_list):
            # make a stable “trial_number” for filenames/logging
            pseudo_trial = i
            rows = []
            score_list = []
            trial_datetime = datetime.now().isoformat()

            for end_date in self.end_dates:
                for seed in self.constants.get("seeds", list(range(5))):
                    score, row = self._run_single(
                        nfet=int(p["nfet"]),
                        alpha=float(p["reservoir_alpha"]),
                        density=float(p["density"]),
                        rho=float(p["rho"]),
                        ridge_alpha=float(p["ridge_alpha"]),
                        seed=int(seed),
                        end_date=end_date,
                        trial_datetime=trial_datetime,
                        trial_number=pseudo_trial,
                    )
                    row["phase2_rank"] = i
                    rows.append(row)
                    score_list.append(score)

            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"params_{i:02d}.csv"), index=False)

            # summary
            with open(os.path.join(out_dir, f"params_{i:02d}_summary.txt"), "w") as f:
                target_var = self.constants.get("target_var", "SPEI3")
                metric_name = f"nrmse_{target_var}"
                f.write(f"mean_{metric_name}={float(np.mean(score_list))}\nparams={p}\n")


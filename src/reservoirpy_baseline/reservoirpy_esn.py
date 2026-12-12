"""Spatially independent ESN baseline, using ReservoirPy Reservoir and Ridge.

A single ReservoirPy random reservoir (W, Win) is shared by all grid cells;
each grid cell has its own hidden state. Vectorized state propagation implements
the documented ReservoirPy leaky-tanh equation to avoid thousands of Node calls.
One shared ReservoirPy Ridge readout is trained on sampled grid cells.

Data shapes: X and Y are [time, gridcell, variable], where Y[t]=X[t+1].
The final ``horizon`` pairs are held out for autonomous forecasting.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse
from reservoirpy.nodes import Reservoir, Ridge


@dataclass(frozen=True)
class ESNConfig:
    units: int = 500
    sr: float = 0.97
    lr: float = 0.87
    rc_connectivity: float = 0.10
    input_connectivity: float = 1.0
    input_scaling: float = 0.5
    ridge: float = 10.0
    warmup: int = 104
    horizon: int = 13
    ridge_n_sample_nodes: int = 125
    ridge_sample_seed: int = 1
    seed: int = 5
    chunk_nodes: int = 256


class SpatialIndependentESN:
    def __init__(self, config: ESNConfig):
        self.config = config
        self.reservoir: Reservoir | None = None
        self.readout: Ridge | None = None
        self.W = None
        self.Win = None
        self.bias = None

    def _initialize(self, input_dim: int) -> None:
        c = self.config
        reservoir = Reservoir(
            units=c.units, sr=c.sr, lr=c.lr,
            rc_connectivity=c.rc_connectivity,
            input_connectivity=c.input_connectivity,
            input_scaling=c.input_scaling,
            bias=0.0, activation="tanh", dtype=np.float64, seed=c.seed,
        )
        reservoir.initialize(np.zeros((1, input_dim), dtype=np.float64))
        self.reservoir = reservoir
        self.W = sparse.csr_matrix(reservoir.W, dtype=np.float64)
        self.Win = sparse.csr_matrix(reservoir.Win, dtype=np.float64)
        self.bias = np.asarray(reservoir.bias, dtype=np.float64).reshape(-1)
        if self.bias.size == 1:
            self.bias = np.full(c.units, float(self.bias[0]))
        if self.Win.shape != (c.units, input_dim):
            raise ValueError(f"Unexpected Win shape: {self.Win.shape}")
        if self.W.shape != (c.units, c.units):
            raise ValueError(f"Unexpected W shape: {self.W.shape}")

    def _step(self, inputs: np.ndarray, state: np.ndarray) -> np.ndarray:
        # ReservoirPy documents: h'=(1-lr)*h+lr*tanh(Win*u+W*h+b).
        # The shared weights are generated and initialized by ReservoirPy.
        drive = (self.Win @ inputs.T).T + (self.W @ state.T).T
        drive += self.bias
        return (1.0 - self.config.lr) * state + self.config.lr * np.tanh(drive)

    def _collect_states(self, x: np.ndarray, sampled: np.ndarray, n_teacher: int) -> np.ndarray:
        c = self.config
        state = np.zeros((sampled.size, c.units), dtype=np.float64)
        features = np.empty((n_teacher - c.warmup, sampled.size, c.units), dtype=np.float64)
        for t in range(n_teacher):
            state = self._step(x[t, sampled, :], state)
            if t >= c.warmup:
                features[t - c.warmup] = state
        return features

    def fit_forecast(self, x: np.ndarray, y: np.ndarray, *, verbose: bool = True,
                     validate_ridge: bool = False) -> dict[str, Any]:
        """Train using teacher forcing; roll out all grid cells autonomously.

        x,y: [T, N, V], one-week-shifted inputs and targets, finite arrays.
        Returns normalized predictions and truth with shape [horizon,N,V].
        """
        c = self.config
        t0 = perf_counter()
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.shape != y.shape or x.ndim != 3:
            raise ValueError(f"Expected matching [time,node,variable] arrays, got {x.shape}, {y.shape}")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite normalized inputs/targets; check dataset masks")
        time, n_nodes, n_vars = x.shape
        n_teacher = time - c.horizon
        if n_teacher <= c.warmup:
            raise ValueError("Insufficient history after warmup / horizon")
        if c.units <= 0 or c.chunk_nodes <= 0 or c.ridge <= 0:
            raise ValueError("units, chunk_nodes, and ridge must be positive")
        if not (0 < c.lr <= 1 and 0 < c.rc_connectivity <= 1 and 0 < c.input_connectivity <= 1):
            raise ValueError("lr and connectivities must be in (0,1]")
        self._initialize(n_vars)
        rng = np.random.default_rng(c.ridge_sample_seed)
        n_sample = min(c.ridge_n_sample_nodes, n_nodes)
        if n_sample <= 0:
            raise ValueError("ridge_n_sample_nodes must be > 0")
        sampled = np.sort(rng.choice(n_nodes, n_sample, replace=False))
        if verbose:
            print(f"Training ESN: {n_nodes} nodes, {n_vars} vars, {time} pairs, "
                  f"{n_sample} ridge nodes, {c.units} units", flush=True)
        states = self._collect_states(x, sampled, n_teacher)
        # GRC uses next-week Y[t] targets and fit_intercept=False.
        x_fit = states.reshape(-1, c.units)
        y_fit = y[c.warmup:n_teacher, sampled, :].reshape(-1, n_vars)
        self.readout = Ridge(ridge=c.ridge, fit_bias=False)
        self.readout.fit(x_fit, y_fit)
        ridge_validation = None
        if validate_ridge:
            # Optional one-time numerical check against GraphRC's sklearn readout.
            # Both solvers use exactly the same ESN features and next-week targets.
            from sklearn.linear_model import Ridge as SklearnRidge
            reference = SklearnRidge(alpha=c.ridge, fit_intercept=False)
            reference.fit(x_fit, y_fit)
            probe = x_fit[: min(32, x_fit.shape[0])]
            rp_predictions = np.asarray(self.readout.run(probe), dtype=np.float64)
            sklearn_predictions = np.asarray(reference.predict(probe), dtype=np.float64)
            difference = np.abs(rp_predictions - sklearn_predictions)
            ridge_validation = {
                "max_abs_difference": float(difference.max()),
                "mean_abs_difference": float(difference.mean()),
                "relative_difference": float(np.linalg.norm(difference) /
                                             max(np.linalg.norm(sklearn_predictions), 1e-12)),
                "n_probe_rows": int(probe.shape[0]),
            }
            if verbose:
                print(f"Ridge cross-check: {ridge_validation}", flush=True)
        del states, x_fit, y_fit
        t_fit = perf_counter()
        if verbose:
            print(f"Readout fit completed in {t_fit-t0:.1f}s; forecasting all cells", flush=True)

        preds = np.empty((c.horizon, n_nodes, n_vars), dtype=np.float32)
        # Re-run teacher forcing for all nodes in chunks, keeping state separate
        # for each node; avoids storing enormous [time,node,units] tensors.
        for begin in range(0, n_nodes, c.chunk_nodes):
            stop = min(begin + c.chunk_nodes, n_nodes)
            state = np.zeros((stop - begin, c.units), dtype=np.float64)
            for t in range(n_teacher):
                state = self._step(x[t, begin:stop, :], state)
            # Matches GraphRC: first autonomous input is final teacher-forced Y.
            previous = y[n_teacher - 1, begin:stop, :].copy()
            for lead in range(c.horizon):
                state = self._step(previous, state)
                previous = np.asarray(self.readout.run(state), dtype=np.float64)
                # ReservoirPy Ridge.run expects a time-series [T,units] and is
                # stateless; rows here represent independent spatial cells.
                if previous.shape != (stop - begin, n_vars):
                    raise RuntimeError(f"Unexpected readout shape {previous.shape}")
                preds[lead, begin:stop] = previous
            if verbose:
                print(f"Forecasted nodes {stop}/{n_nodes}", flush=True)
        truth = y[n_teacher:].astype(np.float32, copy=False)
        train_truth = y[c.warmup:n_teacher]
        # Match Experiment.rollout_error_metrics_from_rollout exactly:
        # lead-wise spatial RMSE normalized by train-period std, then mean leads.
        pooled_scale = float(train_truth.std(ddof=1))
        pooled_week_rmse = np.sqrt(np.mean((preds.astype(np.float64) - truth)**2, axis=(1, 2)))
        metrics = {"nrmse": float(np.mean(pooled_week_rmse / pooled_scale)) if pooled_scale else float('nan'),
                   "rmse_by_lead": pooled_week_rmse.tolist(),
                   "nrmse_by_var": {}, "rmse_by_var": {},
                   "rmse_by_lead_by_var": {}, "nrmse_by_lead_by_var": {}}
        for j in range(n_vars):
            scale = float(train_truth[:, :, j].std(ddof=1))
            week_rmse = np.sqrt(np.mean((preds[:, :, j].astype(np.float64) - truth[:, :, j])**2, axis=1))
            metrics["rmse_by_lead_by_var"][j] = week_rmse.tolist()
            metrics["nrmse_by_lead_by_var"][j] = (week_rmse / scale).tolist() if scale else [float('nan')] * c.horizon
            metrics["nrmse_by_var"][j] = float(np.mean(week_rmse / scale)) if scale else float('nan')
            metrics["rmse_by_var"][j] = float(np.sqrt(np.mean((preds[:, :, j].astype(np.float64) - truth[:, :, j])**2)))
        if ridge_validation is not None:
            metrics["ridge_validation"] = ridge_validation
        metrics["fit_seconds"] = float(t_fit - t0)
        metrics["total_seconds"] = float(perf_counter() - t0)
        metrics["n_nodes"] = int(n_nodes)
        metrics["n_training_weeks"] = int(n_teacher-c.warmup)
        return {"predictions": preds, "truth": truth, "metrics": metrics, "sampled_nodes": sampled}

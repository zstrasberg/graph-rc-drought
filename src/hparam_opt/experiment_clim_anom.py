from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch
import torch_geometric
from sklearn.linear_model import Ridge, RidgeCV

from src.networks.dataloaders_3options import DataModule
from src.networks.reservoir import Reservoir, StopGrad
# from src.networks.utils import DirectProbe, build_knn_graph, nx2pyg
from src.networks.utils import build_knn_graph, nx2pyg

@dataclass
class ExperimentConfig:
    region: str
    var_names: List[str]
    start_date: str
    end_date: str

    nfet: int
    alpha: float
    density: float
    rho: float
    ridge_alpha: Optional[float] = None
    n_rollout_weeks: int = 26
    n_warmup_weeks: int = 104
    k_knn: int = 8
    device: str = "cpu"
    use_clim_anom: bool = False
    normalization_methods: Optional[Dict[str, str]] = None
    default_normalization: str = "gridcell"
    # Ridge solver options
    ridge_tol: float = 1e-3
    ridge_max_iter: int = 500
    ridge_lsqr_threshold_gb: float = 25.0

    # Number of spatial nodes used to fit ridge.
    # None means use every node.
    ridge_n_sample_nodes: Optional[int] = None
    ridge_sample_seed: int = 0
    
    # If True, reconstruct the teacher-forced training period.
    # Useful for diagnostics/plotting, but expensive for hparam optimization.
    predict_train_period: bool = True
    

class Experiment:
    def __init__(self, config: ExperimentConfig):
        self.config = config

        self.region = config.region
        self.start_date = config.start_date
        self.end_date = config.end_date
        self.var_names = config.var_names
        self.use_clim_anom = config.use_clim_anom
        self.normalization_methods = config.normalization_methods
        self.default_normalization = config.default_normalization

        self.n_rollout_weeks = config.n_rollout_weeks
        self.n_warmup_weeks = config.n_warmup_weeks
        self.k_knn = config.k_knn

        self.nfet = config.nfet
        self.alpha = config.alpha
        #self.alpha = torch.norm() to randomly create an array of alphas 
        self.density = config.density
        self.rho = config.rho
        self.ridge_alpha = config.ridge_alpha

        self.device = config.device

        # placeholders set later
        self.ds = None
        self.inpt = None
        self.outp = None
        self.edge_index = None
        self.n_vars: Optional[int] = None
        self.n_train_weeks: Optional[int] = None
        
        self.ridge_tol = config.ridge_tol
        self.ridge_max_iter = config.ridge_max_iter
        self.ridge_lsqr_threshold_gb = config.ridge_lsqr_threshold_gb

        self.ridge_n_sample_nodes = config.ridge_n_sample_nodes
        self.ridge_sample_seed = config.ridge_sample_seed
        self.predict_train_period = config.predict_train_period

    # -------------------------
    # Data / graph / model
    # -------------------------
    def load_data(self):
        module = DataModule(
            region=self.region,
            var_names=self.var_names,
            start_date=self.start_date,
            end_date=self.end_date,
            batch_size=32,
            n_rollout_weeks=self.n_rollout_weeks,
            use_clim_anom=self.use_clim_anom,
            normalization_methods=self.normalization_methods,
            default_normalization=self.default_normalization,
        )
        self.ds = module.dataset

        X, Y = self.ds.X, self.ds.Y
        self.x_space, self.y_space = self.ds.x_space, self.ds.y_space

        # [1, time, nodes, vars]
        self.inpt = X.unsqueeze(0).transpose(2, 3).float().to(self.device)
        self.outp = Y.unsqueeze(0).transpose(2, 3).float().to(self.device)

        self.n_vars = self.inpt.shape[-1]   
        T = self.inpt.shape[1]

        self.n_train_weeks = T - self.n_rollout_weeks - self.n_warmup_weeks
        if self.n_train_weeks <= 0:
            raise ValueError(
                f"Invalid split: T={T}, warmup={self.n_warmup_weeks}, "
                f"rollout={self.n_rollout_weeks} -> n_train_weeks={self.n_train_weeks} (must be > 0)."
            )

    def build_graph(self):
        # Your earlier working usage: build_knn_graph(y_space, x_space, k)
        g = build_knn_graph(self.y_space.numpy(), self.x_space.numpy(), k=self.k_knn)
        edge_index = nx2pyg(g)

        if not torch.is_tensor(edge_index):
            edge_index = torch.tensor(edge_index, dtype=torch.long)

        self.edge_index = edge_index.to(self.device)

    def build_reservoir(self):
        if self.n_vars is None:
            raise RuntimeError("Call load_data() before build_reservoir().")

        net = torch.nn.ModuleList([
            torch_geometric.nn.GCNConv(self.n_vars, self.nfet),
            Reservoir(n_hidden=self.nfet, alpha=self.alpha, density=self.density, rho=self.rho),
            StopGrad(),
        ]).to(self.device)

        return net
    
    def make_ridge_sampled_nodes(self) -> Optional[torch.Tensor]:
        """
        Choose a fixed random subset of spatial nodes for fitting ridge.

        Returns
        -------
        sampled_nodes : torch.Tensor or None
            Tensor of node indices on self.device, or None if using all nodes.
        """
        if self.inpt is None:
            raise RuntimeError("Call load_data() before make_ridge_sampled_nodes().")

        n_nodes = self.inpt.shape[2]

        if self.ridge_n_sample_nodes is None:
            print(f"Fitting ridge with all {n_nodes:,} nodes.")
            return None

        n_sample = min(self.ridge_n_sample_nodes, n_nodes)
        rng = np.random.default_rng(self.ridge_sample_seed)

        sampled_nodes_np = np.sort(
            rng.choice(
                n_nodes,
                size=n_sample,
                replace=False,
            )
        )

        sampled_nodes = torch.as_tensor(
            sampled_nodes_np,
            dtype=torch.long,
            device=self.device,
        )

        print(
            f"Fitting ridge with {n_sample:,} of {n_nodes:,} nodes "
            f"({100 * n_sample / n_nodes:.1f}%)."
        )

        return sampled_nodes
    # -------------------------
    # Teacher forced pass
    # -------------------------
    def run_teacher_forced(self, net: torch.nn.ModuleList, edge_index: torch.Tensor):
        """
        Run teacher-forced warmup + training.

        Important memory behavior:
        - Graph/GCN/reservoir still run on ALL nodes.
        - If ridge_n_sample_nodes is not None, only sampled-node features
          are stored for ridge fitting.
        - Full all-node train features are only stored if
          predict_train_period=True.

        Returns
        -------
        train_feats_for_ridge : torch.Tensor
            [1, train, sampled_nodes_or_all_nodes, nfet]
        train_feats_full : torch.Tensor or None
            [1, train, all_nodes, nfet] if predict_train_period=True,
            otherwise None.
        state : Any
            Final reservoir state after teacher-forced warmup + train.
        sampled_nodes : torch.Tensor or None
            Node indices used for ridge fitting, or None if using all nodes.
        """
        warmup = self.n_warmup_weeks
        t_train = self.n_train_weeks

        sampled_nodes = self.make_ridge_sampled_nodes()

        state = None
        train_feats_for_ridge = []
        train_feats_full = [] if self.predict_train_period else None

        # total teacher-forced steps = warmup + train
        for t in range(warmup + t_train):
            # These operations still happen on ALL nodes.
            x = net[0](self.inpt[:, t], edge_index)  # [1, nodes, nfet]
            x, state = net[1](x, state)              # [1, nodes, nfet]
            x = net[2](x)

            if t >= warmup:
                if sampled_nodes is None:
                    # Ridge uses all nodes.
                    train_feats_for_ridge.append(x.detach())

                    # If reconstructing train period, this is the same tensor.
                    if self.predict_train_period:
                        train_feats_full.append(x.detach())

                else:
                    # Ridge uses sampled nodes only.
                    train_feats_for_ridge.append(
                        x.index_select(dim=1, index=sampled_nodes).detach()
                    )

                    # Optional expensive diagnostic path: save all-node features.
                    if self.predict_train_period:
                        train_feats_full.append(x.detach())

        train_feats_for_ridge = torch.stack(train_feats_for_ridge, dim=1)

        if self.predict_train_period:
            train_feats_full = torch.stack(train_feats_full, dim=1)
        else:
            train_feats_full = None

        return train_feats_for_ridge, train_feats_full, state, sampled_nodes
    
    def fit_ridge_regression(
        self,
        train_feats_for_ridge: torch.Tensor,
        sampled_nodes: Optional[torch.Tensor],
    ):
        """
        Fit ridge readout.

        train_feats_for_ridge is already sampled if ridge_n_sample_nodes
        is not None, so this function does not need to slice a giant
        all-node activity tensor.
        """
        warmup = self.n_warmup_weeks
        t_train = self.n_train_weeks

        target_train = self.outp[:, warmup:warmup + t_train]

        if sampled_nodes is not None:
            target_fit = target_train.index_select(dim=2, index=sampled_nodes)
        else:
            target_fit = target_train

        # -----------------------------------------------------
        # Reshape after node sampling/storage decision
        # -----------------------------------------------------
        Xr = (
            train_feats_for_ridge
            .reshape(-1, self.nfet)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

        Yr = (
            target_fit
            .reshape(-1, self.n_vars)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

        xr_gb = Xr.nbytes / 1e9

        print(f"Xr shape: {Xr.shape}, GB: {xr_gb:.3f}")
        print(f"Yr shape: {Yr.shape}, GB: {Yr.nbytes / 1e9:.3f}")
        
        # -----------------------------------------------------
        # Fit ridge
        # -----------------------------------------------------
        if self.ridge_alpha is None:
            if sampled_nodes is not None:
                print(
                    "Warning: RidgeCV alpha is being selected using the "
                    "sampled nodes only."
                )

            alphas = np.logspace(-6, 2, 25)

            ridge = RidgeCV(
                alphas=alphas,
                cv=None,
                fit_intercept=False,
            )

            ridge.fit(Xr, Yr)

            self.ridge_alpha = float(ridge.alpha_)
            print(f"Selected ridge alpha: {self.ridge_alpha:.6g}")

        else:
            if xr_gb > self.ridge_lsqr_threshold_gb:
                print(
                    f"Using LSQR because Xr is {xr_gb:.2f} GB. "
                    f"tol={self.ridge_tol}, "
                    f"max_iter={self.ridge_max_iter}"
                )

                ridge = Ridge(
                    alpha=self.ridge_alpha,
                    fit_intercept=False,
                    solver="lsqr",
                    tol=self.ridge_tol,
                    max_iter=self.ridge_max_iter,
                )

            else:
                print(
                    f"Using default Ridge solver because Xr is "
                    f"{xr_gb:.2f} GB."
                )

                ridge = Ridge(
                    alpha=self.ridge_alpha,
                    fit_intercept=False,
                )

            ridge.fit(Xr, Yr)

        if getattr(ridge, "n_iter_", None) is not None:
            print("Ridge iterations:", ridge.n_iter_)

        return ridge

    def reconstruct_teacher_forced(self, ridge: Ridge, train_feats: torch.Tensor) -> torch.Tensor:
        """
        Step 4: reconstruct predictions on the training window using ridge.
        train_feats: [1, t_train, nodes, nfet]
        returns:     [1, t_train, nodes, n_vars]
        """
        if train_feats is None:
            raise ValueError(
                "train_feats is None. Set predict_train_period=True if you "
                "want to reconstruct the training period."
            )

        train_np = train_feats.reshape(-1, self.nfet).detach().cpu().numpy()
        train_yhat = ridge.predict(train_np)

        train_yhat = torch.tensor(train_yhat, dtype=torch.float32).reshape(
            1, self.n_train_weeks, self.inpt.shape[2], self.n_vars
        ).to(self.device)

        return train_yhat

    # -------------------------
    # Rollout
    # -------------------------
    @torch.no_grad()
    def autonomous_rollout(
        self,
        net: torch.nn.ModuleList,
        edge_index: torch.Tensor,
        ridge: Ridge,
        state_init: Any,
    ) -> torch.Tensor:
        """
        Step 5: Autonomous rollout for n_rollout_weeks steps.
        Returns preds: [1, t_test, nodes, n_vars]
        """
        net.eval()
        state_auto = state_init

        warmup = self.n_warmup_weeks
        t_train = self.n_train_weeks
        t_test = self.n_rollout_weeks

        # start rollout from last teacher-forced ground truth output
        y_prev = self.outp[:, warmup + t_train - 1]  # [1, nodes, n_vars]

        preds = []
        for _ in range(t_test):
            x = net[0](y_prev, edge_index)
            x, state_auto = net[1](x, state_auto)
            x = net[2](x)

            x_np = x.reshape(-1, self.nfet).detach().cpu().numpy()
            y_hat = ridge.predict(x_np)
            y_hat = torch.tensor(y_hat, dtype=torch.float32).reshape(
                1, self.inpt.shape[2], self.n_vars
            ).to(self.device)

            preds.append(y_hat)
            y_prev = y_hat

        return torch.stack(preds, dim=1)  # [1, t_test, nodes, n_vars]

    def combine_preds_and_gt(self, train_yhat, preds):
        warmup = self.n_warmup_weeks
        t_train = self.n_train_weeks
        t_test = self.n_rollout_weeks

        full_preds = torch.cat([train_yhat, preds], dim=1)  # [1, t_train+t_test, nodes, n_vars]
        gt = self.outp[:, warmup:warmup + t_train + t_test]

        assert full_preds.shape == gt.shape, (full_preds.shape, gt.shape)
        return full_preds, gt

    def rollout_error_metrics(self, gt: torch.Tensor, preds: torch.Tensor) -> Dict[str, float]:
        """
        Rollout-period nRMSE.

        gt, preds: [1, train+rollout, nodes, n_vars]

        Returns
        -------
        dict with:
            nrmse: pooled nRMSE across all variables/nodes/rollout weeks
            nrmse_by_var: dict mapping var_name -> rollout-period nRMSE
        """
        t_test = self.n_rollout_weeks

        gt_rollout = gt[:, -t_test:, :, :]      # [1, t_test, nodes, vars]
        pr_rollout = preds[:, -t_test:, :, :]   # [1, t_test, nodes, vars]

        gt_train = gt[:, :-t_test, :, :]        # [1, train, nodes, vars]

        # -------------------------------------------------
        # 1) Pooled nRMSE diagnostic
        # -------------------------------------------------
        pooled_scale = gt_train.std()

        if pooled_scale == 0:
            pooled_nrmse = float("nan")
        else:
            rmse_t = ((pr_rollout - gt_rollout) ** 2).mean(dim=(0, 2, 3)).sqrt()
            pooled_nrmse = (rmse_t / pooled_scale).mean().item()

        # -------------------------------------------------
        # 2) Per-variable nRMSE diagnostics
        # -------------------------------------------------
        nrmse_by_var = {}

        for j, var_name in enumerate(self.var_names):
            gt_rollout_j = gt_rollout[..., j]    # [1, t_test, nodes]
            pr_rollout_j = pr_rollout[..., j]    # [1, t_test, nodes]
            gt_train_j = gt_train[..., j]        # [1, train, nodes]

            var_scale = gt_train_j.std()

            if var_scale == 0:
                nrmse_by_var[var_name] = float("nan")
                continue

            rmse_t_j = ((pr_rollout_j - gt_rollout_j) ** 2).mean(dim=(0, 2)).sqrt()
            nrmse_j = (rmse_t_j / var_scale).mean().item()

            nrmse_by_var[var_name] = float(nrmse_j)

        return {
            "nrmse": float(pooled_nrmse),
            "nrmse_by_var": nrmse_by_var,
        }
        
    def rollout_error_metrics_from_rollout(
        self,
        preds_rollout: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Rollout-period nRMSE without reconstructing the training period.

        Parameters
        ----------
        preds_rollout : torch.Tensor
            [1, t_test, nodes, n_vars]

        Returns
        -------
        dict with:
            nrmse: pooled nRMSE across all variables/nodes/rollout weeks
            nrmse_by_var: dict mapping var_name -> rollout-period nRMSE
        """
        warmup = self.n_warmup_weeks
        t_train = self.n_train_weeks
        t_test = self.n_rollout_weeks

        gt_train = self.outp[:, warmup:warmup + t_train]
        gt_rollout = self.outp[:, warmup + t_train:warmup + t_train + t_test]

        assert preds_rollout.shape == gt_rollout.shape, (
            preds_rollout.shape,
            gt_rollout.shape,
        )

        # -------------------------------------------------
        # 1) Pooled nRMSE diagnostic
        # -------------------------------------------------
        pooled_scale = gt_train.std()

        if pooled_scale == 0:
            pooled_nrmse = float("nan")
        else:
            rmse_t = ((preds_rollout - gt_rollout) ** 2).mean(dim=(0, 2, 3)).sqrt()
            pooled_nrmse = (rmse_t / pooled_scale).mean().item()

        # -------------------------------------------------
        # 2) Per-variable nRMSE diagnostics
        # -------------------------------------------------
        nrmse_by_var = {}

        for j, var_name in enumerate(self.var_names):
            gt_rollout_j = gt_rollout[..., j]
            pr_rollout_j = preds_rollout[..., j]
            gt_train_j = gt_train[..., j]

            var_scale = gt_train_j.std()

            if var_scale == 0:
                nrmse_by_var[var_name] = float("nan")
                continue

            rmse_t_j = ((pr_rollout_j - gt_rollout_j) ** 2).mean(dim=(0, 2)).sqrt()
            nrmse_j = (rmse_t_j / var_scale).mean().item()

            nrmse_by_var[var_name] = float(nrmse_j)

        return {
            "nrmse": float(pooled_nrmse),
            "nrmse_by_var": nrmse_by_var,
        }
    # -------------------------
    # End-to-end
    # -------------------------
    def run(self) -> Dict[str, Any]:
        self.load_data()
        self.build_graph()
        net = self.build_reservoir()

        (
            train_feats_for_ridge,
            train_feats_full,
            final_state,
            sampled_nodes,
        ) = self.run_teacher_forced(net, self.edge_index)

        ridge = self.fit_ridge_regression(
            train_feats_for_ridge=train_feats_for_ridge,
            sampled_nodes=sampled_nodes,
        )

        preds_rollout = self.autonomous_rollout(
            net,
            self.edge_index,
            ridge,
            final_state,
        )

        if self.predict_train_period:
            train_yhat = self.reconstruct_teacher_forced(ridge, train_feats_full)
            full_preds, gt = self.combine_preds_and_gt(train_yhat, preds_rollout)
            metrics = self.rollout_error_metrics(gt, full_preds)
            return gt, full_preds, metrics

        else:
            metrics = self.rollout_error_metrics_from_rollout(preds_rollout)

            warmup = self.n_warmup_weeks
            t_train = self.n_train_weeks
            t_test = self.n_rollout_weeks

            gt_rollout = self.outp[
                :,
                warmup + t_train:warmup + t_train + t_test,
                :,
                :,
            ]

            return gt_rollout, preds_rollout, metrics
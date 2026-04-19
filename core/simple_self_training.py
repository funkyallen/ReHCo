import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

from core.runtime_profile import (
    PIN_MEMORY,
    RECOMMENDED_DATALOADER_WORKERS,
    RECOMMENDED_INFERENCE_BATCH_SIZE,
    RECOMMENDED_XGB_DEVICE,
    RECOMMENDED_XGB_N_JOBS,
    autocast_context,
    configure_runtime_profile,
    make_grad_scaler,
)
from core.utils import set_seed


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUNTIME_PROFILE = configure_runtime_profile()


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.net(x))


class PointRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_blocks=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h).squeeze(-1)


class XGBoostSelfTrainingRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        xgb_params=None,
        pseudo_weight=0.5,
        max_pseudo_size=5000,
        standardize_input=False,
        random_state=42,
        verbose=False,
    ):
        self.xgb_params = xgb_params if xgb_params else {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "tree_method": "hist",
            "device": RECOMMENDED_XGB_DEVICE,
            "n_jobs": RECOMMENDED_XGB_N_JOBS,
            "random_state": random_state,
        }
        self.pseudo_weight = pseudo_weight
        self.max_pseudo_size = max_pseudo_size
        self.standardize_input = standardize_input
        self.random_state = random_state
        self.verbose = verbose
        self.scaler_x = StandardScaler()
        self.model = None

    def fit(self, X_labeled, y_labeled, X_unlabeled=None):
        set_seed(self.random_state)
        X_labeled = np.asarray(X_labeled)
        y_labeled = np.asarray(y_labeled)
        X_unlabeled = np.asarray(X_unlabeled) if X_unlabeled is not None and len(X_unlabeled) > 0 else None

        if self.standardize_input:
            X_fit = X_labeled if X_unlabeled is None else np.vstack([X_labeled, X_unlabeled])
            self.scaler_x.fit(X_fit)
            X_labeled = self.scaler_x.transform(X_labeled)
            if X_unlabeled is not None:
                X_unlabeled = self.scaler_x.transform(X_unlabeled)

        params = self.xgb_params.copy()
        params["random_state"] = self.random_state
        self.model = xgb.XGBRegressor(**params)
        self.model.fit(X_labeled, y_labeled)

        if X_unlabeled is not None and len(X_unlabeled) > 0:
            if len(X_unlabeled) > self.max_pseudo_size:
                rng = np.random.RandomState(self.random_state)
                idx = rng.choice(len(X_unlabeled), self.max_pseudo_size, replace=False)
                X_unlabeled = X_unlabeled[idx]
            pseudo_labels = self.model.predict(X_unlabeled)
            X_mix = np.vstack([X_labeled, X_unlabeled])
            y_mix = np.concatenate([y_labeled, pseudo_labels])
            w_mix = np.concatenate(
                [
                    np.ones(len(X_labeled), dtype=float),
                    np.full(len(X_unlabeled), self.pseudo_weight, dtype=float),
                ]
            )
            self.model = xgb.XGBRegressor(**params)
            self.model.fit(X_mix, y_mix, sample_weight=w_mix)

        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Not fitted")
        X = np.asarray(X)
        if self.standardize_input:
            X = self.scaler_x.transform(X)
        return self.model.predict(X)


class NNSelfTrainingRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        hidden_dim=128,
        num_blocks=2,
        dropout=0.1,
        lr=1e-3,
        batch_size=256,
        epochs=100,
        pseudo_weight=0.5,
        max_pseudo_size=5000,
        standardize_input=False,
        random_state=42,
        verbose=False,
    ):
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.pseudo_weight = pseudo_weight
        self.max_pseudo_size = max_pseudo_size
        self.standardize_input = standardize_input
        self.random_state = random_state
        self.verbose = verbose
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.model = None

    def _build_model(self, input_dim):
        return PointRegressor(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
        ).to(DEVICE)

    def _fit_nn(self, X, y, sample_weights=None):
        self.model = self._build_model(X.shape[1])
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        scaler = make_grad_scaler()

        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        w_tensor = torch.tensor(
            sample_weights if sample_weights is not None else np.ones(len(X), dtype=float),
            dtype=torch.float32,
        )

        loader_kwargs = {
            "batch_size": min(self.batch_size, len(X_tensor)),
            "shuffle": True,
            "num_workers": RECOMMENDED_DATALOADER_WORKERS,
            "pin_memory": PIN_MEMORY,
        }
        if RECOMMENDED_DATALOADER_WORKERS > 0:
            loader_kwargs["persistent_workers"] = True

        loader = DataLoader(TensorDataset(X_tensor, y_tensor, w_tensor), **loader_kwargs)

        self.model.train()
        for _ in range(self.epochs):
            for batch_x, batch_y, batch_w in loader:
                batch_x = batch_x.to(DEVICE, non_blocking=torch.cuda.is_available())
                batch_y = batch_y.to(DEVICE, non_blocking=torch.cuda.is_available())
                batch_w = batch_w.to(DEVICE, non_blocking=torch.cuda.is_available())

                optimizer.zero_grad(set_to_none=True)
                with autocast_context():
                    preds = self.model(batch_x)
                    loss = (batch_w * (preds - batch_y) ** 2).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

    def _predict_scaled(self, X):
        X_tensor = torch.tensor(X, dtype=torch.float32)
        preds = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(X_tensor), RECOMMENDED_INFERENCE_BATCH_SIZE):
                batch = X_tensor[start:start + RECOMMENDED_INFERENCE_BATCH_SIZE].to(
                    DEVICE,
                    non_blocking=torch.cuda.is_available(),
                )
                with autocast_context():
                    pred = self.model(batch)
                preds.append(pred.detach().cpu().float().numpy())
        return np.concatenate(preds) if preds else np.array([], dtype=float)

    def fit(self, X_labeled, y_labeled, X_unlabeled=None):
        set_seed(self.random_state)
        X_labeled = np.asarray(X_labeled)
        y_labeled = np.asarray(y_labeled)
        X_unlabeled = np.asarray(X_unlabeled) if X_unlabeled is not None and len(X_unlabeled) > 0 else None

        if self.standardize_input:
            X_fit = X_labeled if X_unlabeled is None else np.vstack([X_labeled, X_unlabeled])
            self.scaler_x.fit(X_fit)
            X_labeled = self.scaler_x.transform(X_labeled)
            if X_unlabeled is not None:
                X_unlabeled = self.scaler_x.transform(X_unlabeled)

        y_labeled_scaled = self.scaler_y.fit_transform(y_labeled.reshape(-1, 1)).flatten()
        self._fit_nn(X_labeled, y_labeled_scaled)

        if X_unlabeled is not None and len(X_unlabeled) > 0:
            if len(X_unlabeled) > self.max_pseudo_size:
                rng = np.random.RandomState(self.random_state)
                idx = rng.choice(len(X_unlabeled), self.max_pseudo_size, replace=False)
                X_unlabeled = X_unlabeled[idx]
            pseudo_scaled = self._predict_scaled(X_unlabeled)
            X_mix = np.vstack([X_labeled, X_unlabeled])
            y_mix = np.concatenate([y_labeled_scaled, pseudo_scaled])
            w_mix = np.concatenate(
                [
                    np.ones(len(X_labeled), dtype=float),
                    np.full(len(X_unlabeled), self.pseudo_weight, dtype=float),
                ]
            )
            self._fit_nn(X_mix, y_mix, sample_weights=w_mix)

        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Not fitted")
        X = np.asarray(X)
        if self.standardize_input:
            X = self.scaler_x.transform(X)
        preds_scaled = self._predict_scaled(X)
        return self.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()




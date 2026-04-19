from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import os
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.co_training import CoTrainingRegressor
from core.drill import Drill
from core.preprocess_utils import load_data, preprocess_data
from core.rankup import RankUp
from core.rehco import ReHCo
from core.ucvme import UCVME
from core.vime import VIME

DATA_DIR = str(ROOT_DIR / "data")
SEEDS = [42, 123, 456, 789, 1011]
DATASETS = ["Ailerons.csv", "Elevators.csv"]
OUTPUT_DIR = str(ROOT_DIR / "results" / "generated" / "high_precision_metrics")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_data_splits(X, y, test_size=0.5, labeled_ratio=0.2, random_state=42):
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    n_labeled = int(len(X_train_full) * labeled_ratio)
    rng = np.random.RandomState(random_state)
    indices = np.arange(len(X_train_full))
    rng.shuffle(indices)
    labeled_idx, unlabeled_idx = indices[:n_labeled], indices[n_labeled:]
    X_labeled = X_train_full.iloc[labeled_idx]
    X_unlabeled = X_train_full.iloc[unlabeled_idx]
    y_labeled = y_train_full[labeled_idx]
    return X_labeled, y_labeled, X_unlabeled, X_test, y_test


def format_sci(val, std):
    if val == 0:
        return "0.00"
    return f"${val:.2e} \\pm {std:.1e}$"


for ds in DATASETS:
    print(f"Dataset: {ds}")
    X, y = load_data(os.path.join(DATA_DIR, ds))
    ds_results = defaultdict(lambda: {"RMSE": [], "MAE": []})

    for seed in SEEDS:
        set_seed(seed)
        X_lbl, y_lbl, X_unl, X_test, y_test = get_data_splits(X, y, random_state=seed)

        scaler_y = StandardScaler()
        y_lbl_scaled = scaler_y.fit_transform(y_lbl.reshape(-1, 1)).flatten()
        X_lbl_s, X_unl_s, X_test_s = preprocess_data(X_lbl, X_unl, X_test)
        input_dim = X_lbl_s.shape[1]

        xgb_params = {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 6,
            "random_state": seed,
            "n_jobs": 4,
        }

        models = [
            ("Supervised XGB", xgb.XGBRegressor(**xgb_params), "supervised", False),
            ("VIME", VIME(input_dim=input_dim, epochs_sup=50, random_state=seed), "semi", True),
            ("DRILL", Drill(input_dim=input_dim, epochs_reg=50, random_state=seed), "semi", True),
            ("UCVME", UCVME(input_dim=input_dim, epochs=100, random_state=seed), "semi", True),
            ("RankUp", RankUp(input_dim=input_dim, epochs=100, random_state=seed), "semi", True),
            ("Co-Training", CoTrainingRegressor(xgb_params=xgb_params, random_state=seed), "semi", False),
            ("ReHCo", ReHCo(random_state=seed, standardize_input=False), "semi", False),
        ]

        for name, model, mode, use_scaled_y in models:
            curr_y = y_lbl_scaled if use_scaled_y else y_lbl
            if mode == "supervised":
                model.fit(X_lbl_s, curr_y)
            else:
                model.fit(X_lbl_s, curr_y, X_unl_s)

            y_pred_raw = model.predict(X_test_s)
            y_pred = (
                scaler_y.inverse_transform(y_pred_raw.reshape(-1, 1)).flatten()
                if use_scaled_y
                else y_pred_raw
            )

            ds_results[name]["RMSE"].append(np.sqrt(mean_squared_error(y_test, y_pred)))
            ds_results[name]["MAE"].append(mean_absolute_error(y_test, y_pred))

    print(f"Summary for {ds}:")
    for name in ds_results:
        m_rmse, s_rmse = np.mean(ds_results[name]["RMSE"]), np.std(ds_results[name]["RMSE"])
        m_mae, s_mae = np.mean(ds_results[name]["MAE"]), np.std(ds_results[name]["MAE"])
        print(f"  {name}:")
        print(f"    RMSE: {format_sci(m_rmse, s_rmse)}")
        print(f"    MAE:  {format_sci(m_mae, s_mae)}")

    pd.DataFrame(
        [
            {
                "dataset": ds,
                "method": name,
                "rmse_mean": np.mean(ds_results[name]["RMSE"]),
                "rmse_std": np.std(ds_results[name]["RMSE"]),
                "mae_mean": np.mean(ds_results[name]["MAE"]),
                "mae_std": np.std(ds_results[name]["MAE"]),
            }
            for name in ds_results
        ]
    ).to_csv(
        os.path.join(OUTPUT_DIR, f"{os.path.splitext(ds)[0]}_high_precision_metrics.csv"),
        index=False,
    )




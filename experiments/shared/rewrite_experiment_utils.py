from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import datetime
import itertools
import json
import os
import platform
import glob
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost as xgb
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.co_training import CoTrainingRegressor
from core.drill import Drill
from core.ft_transformer import FTTransformer
from core.rehco import ReHCo
from core.node_baseline import NODE
from core.preprocess_utils import load_data, preprocess_data
from core.rankup import RankUp
from core.runtime_profile import (
    RECOMMENDED_XGB_DEVICE,
    RECOMMENDED_XGB_N_JOBS,
    configure_runtime_profile,
    print_runtime_profile,
    release_cuda_cache_if_needed,
)
from core.simple_self_training import NNSelfTrainingRegressor, XGBoostSelfTrainingRegressor
from core.ucvme import UCVME
from core.utils import set_seed
from core.vime import VIME

RUNTIME_PROFILE = configure_runtime_profile()

DATA_DIR = str(ROOT_DIR / "data")
DEFAULT_SEEDS = [42, 123, 456, 789, 1011]
TUNING_SCREEN_SEEDS = [42]
TUNING_SEEDS = DEFAULT_SEEDS
TWO_STAGE_TOP_K = 2
TEST_SIZE = 0.50
LABELED_RATIO = 0.20
VALIDATION_RATIO = 0.10
MIN_VALIDATION_SAMPLES = 8
MIN_TRAIN_LABELED_SAMPLES = 8
DEFAULT_VERBOSE = False
DEFAULT_PROTOCOL_NAME = "default_protocol"
TUNED_PROTOCOL_NAME = "tuned_model_only"

REHCO_FIXED_INTERACTION_PARAMS = {
    "unlabeled_weight_ratio": 0.5,
    "adversarial_weight": 1.0,
    "unlabeled_batch_ratio": 0.5,
    "inc_trees": 15,
    "update_schedule": "mid_late",
    "unc_sample_size": 5000,
}

REHCO_FIXED_CALIBRATION_PARAMS = {
    "use_validation_guidance": True,
    "use_validation_mutual_guidance": True,
    "internal_val_ratio": 0.05,
    "fusion_mode": "global_alpha",
    "fusion_folds": 3,
    "fusion_shrinkage": 1.0,
    "alpha_min": 0.1,
    "alpha_complement_shrink": 0.7,
    "uncertainty_alignment_weight": 0.05,
    "mutual_update_shrinkage": 1.0,
    "selfsup_pretrain_mode": "masked_denoise",
    "selfsup_pretrain_epochs": 20,
    "selfsup_mask_ratio": 0.3,
}

REHCO_MODEL_TUNING_GRID = {
    "max_depth": [4, 6],
    "n_estimators": [100, 300],
    "hidden_dim": [128, 256],
    "batch_size": [256, 512],
}

REHCO_XGB_PARAM_KEYS = {"max_depth", "learning_rate", "n_estimators", "subsample"}
REHCO_DIRECT_PARAM_KEYS = {
    "hidden_dim",
    "num_blocks",
    "dropout",
    "lr",
    "batch_size",
    "epochs",
    "alpha_min",
    "alpha_complement_shrink",
    "selfsup_pretrain_mode",
    "selfsup_pretrain_epochs",
    "selfsup_mask_ratio",
}
REHCO_IGNORED_OVERRIDE_KEYS = {
    "unlabeled_batch_ratio",
    "inc_trees",
    "update_schedule",
    "unc_sample_size",
    "uncertainty_alignment_weight",
    "use_validation_guidance",
    "use_validation_mutual_guidance",
    "internal_val_ratio",
    "fusion_mode",
    "fusion_folds",
    "fusion_shrinkage",
    "mutual_update_shrinkage",
}

FAIRNESS_DATASETS = [
    "California_Housing.csv",
    "Bank8FM.csv",
    "Elevators.csv",
]

MECHANISM_DATASETS = [
    "California_Housing.csv",
    "Bank8FM.csv",
    "Elevators.csv",
    "Pol.csv",
    "SGEMM_GPU.csv",
]

FAIRNESS_METHODS = [
    "ReHCo",
    "XGBoost",
    "FT-Transformer",
    "NODE",
    "RankUp",
    "UCVME",
]

LEGACY_MECHANISM_VARIANTS = [
    "ReHCo (Full)",
    "Heterogeneous w/o Gate",
    "NN->GBDT Only",
    "GBDT->NN Only",
    "w/o Mutual Update",
    "Supervised XGBoost",
]

MECHANISM_VARIANTS = [
    "ReHCo (Full)",
    "w/o Unlabeled Data",
    "w/o Self-Supervised Pretrain",
    "NN->GBDT Only",
    "GBDT->NN Only",
    "w/o Mutual Update",
    "w/o Fusion Protection",
]

PRACTICAL_BASELINE_METHODS = [
    "ReHCo",
    "Heterogeneous w/o Gate",
    "XGBoost",
    "XGB Self-Training",
    "NN Self-Training",
]

BENCHMARK_METHODS = [
    "ReHCo",
    "XGBoost",
    "XGB Self-Training",
    "NN Self-Training",
    "Co-Training",
    "VIME",
    "DRILL",
    "UCVME",
    "RankUp",
    "FT-Transformer",
    "NODE",
]

TUNED_MODEL_GRIDS = {
    "XGBoost": {
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "n_estimators": [100, 300],
        "subsample": [0.8, 1.0],
    },
    "ReHCo": REHCO_MODEL_TUNING_GRID,
    "XGB Self-Training": {
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "n_estimators": [100, 300],
        "pseudo_weight": [0.3, 0.5],
    },
    "NN Self-Training": {
        "hidden_dim": [128, 256],
        "dropout": [0.1, 0.2],
        "lr": [3e-4, 1e-3],
        "batch_size": [256, 512],
    },
    "Co-Training": {
        "samples_per_iter": [250, 500],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "hidden_dim": [128, 256],
    },
    "VIME": {
        "mask_p": [0.2, 0.3],
        "lr": [3e-4, 1e-3],
        "epochs_pretext": [10, 20],
        "batch_size": [256, 512],
    },
    "DRILL": {
        "lr": [3e-4, 1e-3],
        "unlabeled_batch_ratio": [0.25, 0.5],
        "n_bins": [None, 10],
        "batch_size": [256, 512],
    },
    "FT-Transformer": {
        "d_token": [96, 192],
        "lr": [1e-4, 3e-4],
        "weight_decay": [1e-5, 1e-4],
        "batch_size": [256, 512],
    },
    "NODE": {
        "num_trees": [64, 128],
        "depth": [4, 6],
        "lr": [3e-4, 1e-3],
        "batch_size": [256, 512],
    },
    "RankUp": {
        "ranking_weight": [0.5, 1.0],
        "consistency_weight": [0.5, 1.0],
        "conf_threshold": [0.7, 0.9],
        "lr": [3e-4, 1e-3],
    },
    "UCVME": {
        "ema_decay": [0.99, 0.995],
        "consistency_weight": [0.5, 1.0],
        "rampup_epochs": [20, 50],
        "lr": [3e-4, 1e-3],
    },
}

DEFAULT_TUNING_PARAMS = {
    "XGBoost": {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 100,
        "subsample": 0.8,
    },
    "ReHCo": {
        "max_depth": 6,
        "n_estimators": 100,
        "hidden_dim": 128,
        "batch_size": 256,
    },
    "XGB Self-Training": {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 100,
        "pseudo_weight": 0.5,
    },
    "NN Self-Training": {
        "hidden_dim": 128,
        "dropout": 0.1,
        "lr": 1e-3,
        "batch_size": 256,
    },
    "Co-Training": {
        "samples_per_iter": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "hidden_dim": 128,
    },
    "VIME": {
        "mask_p": 0.3,
        "lr": 1e-3,
        "epochs_pretext": 20,
        "batch_size": 256,
    },
    "DRILL": {
        "lr": 1e-3,
        "unlabeled_batch_ratio": 0.5,
        "n_bins": None,
        "batch_size": 256,
    },
    "FT-Transformer": {
        "d_token": 192,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "batch_size": 256,
    },
    "NODE": {
        "num_trees": 128,
        "depth": 6,
        "lr": 1e-3,
        "batch_size": 256,
    },
    "RankUp": {
        "ranking_weight": 1.0,
        "consistency_weight": 1.0,
        "conf_threshold": 0.9,
        "lr": 1e-3,
    },
    "UCVME": {
        "ema_decay": 0.99,
        "consistency_weight": 1.0,
        "rampup_epochs": 50,
        "lr": 1e-3,
    },
}

FAIRNESS_GRIDS = TUNED_MODEL_GRIDS

REHCO_CONFIG_ALIASES = {
    "ReHCo": "ReHCo",
    "Heterogeneous w/o Gate": "ReHCo",
    "ReHCo (Full)": "ReHCo",
    "w/o Unlabeled Data": "ReHCo",
    "w/o Self-Supervised Pretrain": "ReHCo",
    "NN->GBDT Only": "ReHCo",
    "GBDT->NN Only": "ReHCo",
    "w/o Mutual Update": "ReHCo",
    "w/o Fusion Protection": "ReHCo",
}


class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def print_repro_info():
    print("Reproducibility:")
    print(f"  - OS: {platform.platform()}")
    print(f"  - Python: {sys.version.split()[0]}")
    print(f"  - numpy: {np.__version__}")
    print(f"  - pandas: {pd.__version__}")
    print(f"  - sklearn: {sklearn.__version__}")
    print(f"  - xgboost: {xgb.__version__}")
    print(f"  - torch: {torch.__version__}")
    print(f"  - cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  - cuda_version: {torch.version.cuda}")
        print(f"  - cudnn_version: {torch.backends.cudnn.version()}")
        print(f"  - cudnn_deterministic: {torch.backends.cudnn.deterministic}")
        print(f"  - cudnn_benchmark: {torch.backends.cudnn.benchmark}")
    print_runtime_profile(RUNTIME_PROFILE)


def timestamp_now():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def get_dataset_path(dataset_name):
    return os.path.join(DATA_DIR, dataset_name)


def get_data_splits(X, y, test_size=TEST_SIZE, labeled_ratio=LABELED_RATIO, random_state=42):
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    n_total_train = len(X_train_full)
    n_labeled = int(n_total_train * labeled_ratio)

    rng = np.random.RandomState(random_state)
    indices = np.arange(n_total_train)
    rng.shuffle(indices)

    labeled_idx = indices[:n_labeled]
    unlabeled_idx = indices[n_labeled:]

    if hasattr(X_train_full, "iloc"):
        X_labeled = X_train_full.iloc[labeled_idx]
        X_unlabeled = X_train_full.iloc[unlabeled_idx]
    else:
        X_labeled = X_train_full[labeled_idx]
        X_unlabeled = X_train_full[unlabeled_idx]

    y_labeled = y_train_full[labeled_idx]
    return X_labeled, y_labeled, X_unlabeled, X_test, y_test


def split_labeled_train_validation(
    X_labeled,
    y_labeled,
    validation_ratio=VALIDATION_RATIO,
    random_state=42,
):
    n_labeled = len(y_labeled)
    if n_labeled <= 1:
        raise ValueError("At least two labeled samples are required to create a validation split.")

    rng = np.random.RandomState(random_state)
    indices = np.arange(n_labeled)
    rng.shuffle(indices)

    val_size = int(round(n_labeled * validation_ratio))
    val_size = max(1, max(MIN_VALIDATION_SAMPLES, val_size))
    max_val_size = max(1, n_labeled - MIN_TRAIN_LABELED_SAMPLES)
    val_size = min(val_size, max_val_size)

    if val_size >= n_labeled:
        val_size = max(1, n_labeled - 1)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    if hasattr(X_labeled, "iloc"):
        X_train_labeled = X_labeled.iloc[train_idx]
        X_val = X_labeled.iloc[val_idx]
    else:
        X_train_labeled = X_labeled[train_idx]
        X_val = X_labeled[val_idx]

    y_train_labeled = y_labeled[train_idx]
    y_val = y_labeled[val_idx]
    return X_train_labeled, y_train_labeled, X_val, y_val


def get_data_splits_with_validation(
    X,
    y,
    test_size=TEST_SIZE,
    labeled_ratio=LABELED_RATIO,
    validation_ratio=VALIDATION_RATIO,
    random_state=42,
):
    X_labeled, y_labeled, X_unlabeled, X_test, y_test = get_data_splits(
        X,
        y,
        test_size=test_size,
        labeled_ratio=labeled_ratio,
        random_state=random_state,
    )
    X_train_labeled, y_train_labeled, X_val, y_val = split_labeled_train_validation(
        X_labeled,
        y_labeled,
        validation_ratio=validation_ratio,
        random_state=random_state,
    )
    return X_train_labeled, y_train_labeled, X_val, y_val, X_unlabeled, X_test, y_test


def iter_grid(grid):
    keys = sorted(grid.keys())
    for values in itertools.product(*(grid[key] for key in keys)):
        yield dict(zip(keys, values))


def format_params(params):
    return json.dumps(params or {}, sort_keys=True)


def params_equal(a, b):
    return format_params(a) == format_params(b)


def load_frozen_configs(config_json_path):
    if not config_json_path:
        return {}
    with open(config_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_tagged_config_json(log_dir, tag, prefix="rehco_frozen_configs"):
    if not log_dir or not tag:
        return ""
    pattern = os.path.join(log_dir, f"{prefix}_*_{tag}.json")
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else ""


def resolve_frozen_params(config_map, dataset_name, method_or_variant_name):
    if not config_map:
        return None
    dataset_cfg = config_map.get(dataset_name, {})
    lookup_name = REHCO_CONFIG_ALIASES.get(method_or_variant_name, method_or_variant_name)
    params = dataset_cfg.get(lookup_name)
    return dict(params) if params else None


def build_xgb_params(random_state, overrides=None):
    params = {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "tree_method": "hist",
        "device": RECOMMENDED_XGB_DEVICE,
        "n_jobs": RECOMMENDED_XGB_N_JOBS,
        "random_state": random_state,
    }
    if overrides:
        params.update(overrides)
    return params


def split_rehco_model_params(params):
    params = dict(params or {})
    xgb_overrides = {}
    for key in list(params.keys()):
        if key in REHCO_XGB_PARAM_KEYS:
            xgb_overrides[key] = params.pop(key)

    if "xgb_params" in params:
        nested_xgb = dict(params.pop("xgb_params") or {})
        nested_xgb.update(xgb_overrides)
        xgb_overrides = nested_xgb

    direct_params = {}
    for key in list(params.keys()):
        if key in REHCO_DIRECT_PARAM_KEYS:
            direct_params[key] = params.pop(key)

    for key in list(params.keys()):
        if key in REHCO_IGNORED_OVERRIDE_KEYS:
            params.pop(key)

    direct_params.update(params)
    return direct_params, xgb_overrides


def build_rehco_params(seed, overrides=None):
    direct_params, xgb_overrides = split_rehco_model_params(overrides)
    params = dict(REHCO_FIXED_INTERACTION_PARAMS)
    params.update(REHCO_FIXED_CALIBRATION_PARAMS)
    params.update(direct_params)
    params["xgb_params"] = build_xgb_params(seed, xgb_overrides)
    return params


def get_effective_logged_params(method_name, params=None):
    params = dict(params or {})

    if method_name in REHCO_CONFIG_ALIASES:
        direct_params, xgb_overrides = split_rehco_model_params(params)
        logged = dict(REHCO_FIXED_INTERACTION_PARAMS)
        logged.update(
            {
                "use_validation_guidance": direct_params.get(
                    "use_validation_guidance",
                    REHCO_FIXED_CALIBRATION_PARAMS["use_validation_guidance"],
                ),
                "use_validation_mutual_guidance": direct_params.get(
                    "use_validation_mutual_guidance",
                    REHCO_FIXED_CALIBRATION_PARAMS["use_validation_mutual_guidance"],
                ),
                "internal_val_ratio": direct_params.get(
                    "internal_val_ratio",
                    REHCO_FIXED_CALIBRATION_PARAMS["internal_val_ratio"],
                ),
                "fusion_mode": direct_params.get("fusion_mode", REHCO_FIXED_CALIBRATION_PARAMS["fusion_mode"]),
                "fusion_folds": direct_params.get("fusion_folds", REHCO_FIXED_CALIBRATION_PARAMS["fusion_folds"]),
                "fusion_shrinkage": direct_params.get(
                    "fusion_shrinkage",
                    REHCO_FIXED_CALIBRATION_PARAMS["fusion_shrinkage"],
                ),
                "alpha_min": direct_params.get(
                    "alpha_min",
                    REHCO_FIXED_CALIBRATION_PARAMS["alpha_min"],
                ),
                "alpha_complement_shrink": direct_params.get(
                    "alpha_complement_shrink",
                    REHCO_FIXED_CALIBRATION_PARAMS["alpha_complement_shrink"],
                ),
                "selfsup_pretrain_mode": direct_params.get(
                    "selfsup_pretrain_mode",
                    REHCO_FIXED_CALIBRATION_PARAMS["selfsup_pretrain_mode"],
                ),
                "selfsup_pretrain_epochs": direct_params.get(
                    "selfsup_pretrain_epochs",
                    REHCO_FIXED_CALIBRATION_PARAMS["selfsup_pretrain_epochs"],
                ),
                "selfsup_mask_ratio": direct_params.get(
                    "selfsup_mask_ratio",
                    REHCO_FIXED_CALIBRATION_PARAMS["selfsup_mask_ratio"],
                ),
                "unlabeled_batch_ratio": REHCO_FIXED_INTERACTION_PARAMS["unlabeled_batch_ratio"],
                "inc_trees": REHCO_FIXED_INTERACTION_PARAMS["inc_trees"],
                "update_schedule": REHCO_FIXED_INTERACTION_PARAMS["update_schedule"],
                "unc_sample_size": REHCO_FIXED_INTERACTION_PARAMS["unc_sample_size"],
                "uncertainty_alignment_weight": REHCO_FIXED_CALIBRATION_PARAMS["uncertainty_alignment_weight"],
                "hidden_dim": direct_params.get("hidden_dim", 128),
                "batch_size": direct_params.get("batch_size", 256),
                "dropout": direct_params.get("dropout", 0.1),
                "lr": direct_params.get("lr", 1e-3),
                "use_unlabeled_data": direct_params.get("use_unlabeled_data", True),
                "max_depth": xgb_overrides.get("max_depth", 6),
                "learning_rate": xgb_overrides.get("learning_rate", 0.05),
                "n_estimators": xgb_overrides.get("n_estimators", 100),
                "subsample": xgb_overrides.get("subsample", 0.8),
            }
        )
        if method_name == "Heterogeneous w/o Gate":
            logged["use_reliability_gate"] = False
        elif method_name == "w/o Unlabeled Data":
            logged["use_unlabeled_data"] = False
            logged["selfsup_pretrain_mode"] = "none"
            logged["selfsup_pretrain_epochs"] = 0
        elif method_name == "w/o Self-Supervised Pretrain":
            logged["selfsup_pretrain_mode"] = "none"
            logged["selfsup_pretrain_epochs"] = 0
        elif method_name == "w/o Fusion Protection":
            logged["alpha_min"] = 0.0
            logged["alpha_complement_shrink"] = 1.0
        return logged

    if method_name in {"XGBoost", "Supervised XGBoost", "XGB Self-Training"}:
        return {
            "max_depth": params.get("max_depth", 6),
            "learning_rate": params.get("learning_rate", 0.05),
            "n_estimators": params.get("n_estimators", 100),
            "subsample": params.get("subsample", 0.8),
        }

    if method_name == "NN Self-Training":
        return {
            "hidden_dim": params.get("hidden_dim", 128),
            "dropout": params.get("dropout", 0.1),
            "lr": params.get("lr", 1e-3),
            "batch_size": params.get("batch_size", 256),
        }

    return params


def build_method(method_name, seed, input_dim, params=None, verbose=False):
    params = params or {}

    if method_name == "XGBoost":
        return xgb.XGBRegressor(**build_xgb_params(seed, params)), "supervised", False
    if method_name == "ReHCo":
        return (
            ReHCo(
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                **build_rehco_params(seed, params),
            ),
            "semi",
            False,
        )
    if method_name == "Heterogeneous w/o Gate":
        rehco_params = build_rehco_params(seed, params)
        rehco_params["use_reliability_gate"] = False
        return (
            ReHCo(
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                **rehco_params,
            ),
            "semi",
            False,
        )
    if method_name == "XGB Self-Training":
        xgb_overrides = {
            key: value
            for key, value in params.items()
            if key in REHCO_XGB_PARAM_KEYS
        }
        extra_params = {
            key: value
            for key, value in params.items()
            if key not in REHCO_XGB_PARAM_KEYS
        }
        return (
            XGBoostSelfTrainingRegressor(
                xgb_params=build_xgb_params(seed, xgb_overrides),
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                **extra_params,
            ),
            "semi",
            False,
        )
    if method_name == "NN Self-Training":
        return (
            NNSelfTrainingRegressor(
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                **params,
            ),
            "semi",
            False,
        )
    if method_name == "FT-Transformer":
        return (
            FTTransformer(input_dim=input_dim, random_state=seed, verbose=verbose, **params),
            "semi",
            True,
        )
    if method_name == "NODE":
        return (
            NODE(input_dim=input_dim, random_state=seed, verbose=verbose, **params),
            "semi",
            True,
        )
    if method_name == "RankUp":
        return (
            RankUp(input_dim=input_dim, random_state=seed, verbose=verbose, **params),
            "semi",
            True,
        )
    if method_name == "UCVME":
        return (
            UCVME(input_dim=input_dim, random_state=seed, verbose=verbose, **params),
            "semi",
            True,
        )
    if method_name == "VIME":
        return (
            VIME(input_dim=input_dim, random_state=seed, verbose=verbose, **params),
            "semi",
            True,
        )
    if method_name == "DRILL":
        return (
            Drill(input_dim=input_dim, random_state=seed, verbose=verbose, **params),
            "semi",
            True,
        )
    if method_name == "Co-Training":
        xgb_overrides = {
            key: value
            for key, value in params.items()
            if key in REHCO_XGB_PARAM_KEYS
        }
        extra_params = {
            key: value
            for key, value in params.items()
            if key not in REHCO_XGB_PARAM_KEYS
        }
        return (
            CoTrainingRegressor(
                random_state=seed,
                verbose=verbose,
                standardize_input=True,
                xgb_params=build_xgb_params(seed, xgb_overrides),
                **extra_params,
            ),
            "semi",
            False,
        )
    raise ValueError(f"Unsupported method: {method_name}")


def build_mechanism_variant(variant_name, seed, input_dim=None, params=None, verbose=False):
    if variant_name == "Supervised XGBoost":
        return xgb.XGBRegressor(**build_xgb_params(seed, params)), "supervised", False
    if variant_name == "ReHCo (Full)":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": True,
            "enable_xgb_to_nn": True,
        }
    elif variant_name == "w/o Unlabeled Data":
        base_params = {
            "use_ensemble": True,
            "use_mutual_update": False,
            "enable_nn_to_xgb": False,
            "enable_xgb_to_nn": False,
            "use_unlabeled_data": False,
            "selfsup_pretrain_mode": "none",
            "selfsup_pretrain_epochs": 0,
        }
    elif variant_name == "w/o Self-Supervised Pretrain":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": True,
            "enable_xgb_to_nn": True,
            "selfsup_pretrain_mode": "none",
            "selfsup_pretrain_epochs": 0,
        }
    elif variant_name == "Heterogeneous w/o Gate":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": True,
            "enable_xgb_to_nn": True,
            "use_reliability_gate": False,
        }
    elif variant_name == "NN->GBDT Only":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": True,
            "enable_xgb_to_nn": False,
        }
    elif variant_name == "GBDT->NN Only":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": False,
            "enable_xgb_to_nn": True,
        }
    elif variant_name == "w/o Mutual Update":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": False,
            "enable_xgb_to_nn": False,
        }
    elif variant_name == "w/o Fusion Protection":
        base_params = {
            "use_ensemble": True,
            "enable_nn_to_xgb": True,
            "enable_xgb_to_nn": True,
            "alpha_min": 0.0,
            "alpha_complement_shrink": 1.0,
        }
    else:
        raise ValueError(f"Unsupported mechanism variant: {variant_name}")

    merged_params = build_rehco_params(seed, params)
    merged_params.update(base_params)

    return (
        ReHCo(
            random_state=seed,
            verbose=verbose,
            standardize_input=False,
            **merged_params,
        ),
        "semi",
        False,
    )


def evaluate_model(
    model_name,
    seed,
    X_labeled,
    y_labeled,
    X_unlabeled,
    X_eval,
    y_eval,
    params=None,
    verbose=False,
    builder=build_method,
):
    set_seed(seed)

    payload = prepare_processed_payload(
        X_labeled=X_labeled,
        y_labeled=y_labeled,
        X_unlabeled=X_unlabeled,
        X_eval=X_eval,
        y_eval=y_eval,
    )
    return evaluate_preprocessed_model(
        model_name=model_name,
        seed=seed,
        payload=payload,
        params=params,
        verbose=verbose,
        builder=builder,
    )


def prepare_processed_payload(X_labeled, y_labeled, X_unlabeled, X_eval, y_eval, X_val=None, y_val=None):
    transform_targets = [X_eval]
    has_validation = X_val is not None and y_val is not None
    if has_validation:
        transform_targets.insert(0, X_val)

    processed_arrays = preprocess_data(X_labeled, X_unlabeled, *transform_targets)
    X_lbl_proc = processed_arrays[0]
    X_unl_proc = processed_arrays[1]
    if has_validation:
        X_val_proc = processed_arrays[2]
        X_eval_proc = processed_arrays[3]
    else:
        X_val_proc = None
        X_eval_proc = processed_arrays[2]

    payload = {
        "X_labeled_proc": X_lbl_proc,
        "X_unlabeled_proc": X_unl_proc,
        "X_eval_proc": X_eval_proc,
        "y_labeled": y_labeled,
        "y_eval": y_eval,
        "input_dim": X_lbl_proc.shape[1],
    }
    if has_validation:
        payload["X_val_proc"] = X_val_proc
        payload["y_val"] = y_val
    return payload


def evaluate_preprocessed_model(
    model_name,
    seed,
    payload,
    params=None,
    verbose=False,
    builder=build_method,
):
    set_seed(seed)

    X_lbl_proc = payload["X_labeled_proc"]
    X_unl_proc = payload["X_unlabeled_proc"]
    X_eval_proc = payload["X_eval_proc"]
    y_labeled = payload["y_labeled"]
    y_eval = payload["y_eval"]
    input_dim = payload["input_dim"]
    X_val_proc = payload.get("X_val_proc")
    y_val = payload.get("y_val")

    model, mode, use_scaled_y = builder(model_name, seed, input_dim, params=params, verbose=verbose)

    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_labeled.reshape(-1, 1)).flatten() if use_scaled_y else y_labeled

    start_time = time.time()
    if mode == "supervised":
        model.fit(X_lbl_proc, y_train)
    else:
        model.fit(X_lbl_proc, y_train, X_unl_proc)
    elapsed = time.time() - start_time

    y_pred_raw = model.predict(X_eval_proc)
    if use_scaled_y:
        y_pred = scaler_y.inverse_transform(y_pred_raw.reshape(-1, 1)).flatten()
    else:
        y_pred = y_pred_raw

    rmse = np.sqrt(mean_squared_error(y_eval, y_pred))
    r2 = r2_score(y_eval, y_pred)
    mae = mean_absolute_error(y_eval, y_pred)
    release_cuda_cache_if_needed()
    result = {
        "RMSE": rmse,
        "R2": r2,
        "MAE": mae,
        "Time": elapsed,
    }
    if hasattr(model, "fusion_requested_mode_"):
        result.update(
            {
                "FusionRequestedMode": getattr(model, "fusion_requested_mode_", None),
                "FusionEffectiveMode": getattr(model, "fusion_effective_mode_", None),
                "FusionAlpha": float(getattr(model, "fusion_global_alpha_", 0.5)),
                "FusionFallback": getattr(model, "fusion_fallback_reason_", None),
                "FusionBeta": json.dumps(
                    np.asarray(getattr(model, "fusion_beta_", [])).tolist(),
                    ensure_ascii=False,
                )
                if getattr(model, "fusion_beta_", None) is not None
                else "",
                "FusionMetrics": json.dumps(
                    getattr(model, "fusion_oof_metrics_", {}),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
    if hasattr(model, "mutual_update_fallback_reason_"):
        result.update(
            {
                "MutualBlendAlpha": float(getattr(model, "pseudo_blend_alpha_", 0.7)),
                "MutualNnToXgbScale": float(getattr(model, "nn_to_xgb_update_scale_", 1.0)),
                "MutualXgbToNnScale": float(getattr(model, "xgb_to_nn_distill_scale_", 1.0)),
                "MutualFallback": getattr(model, "mutual_update_fallback_reason_", None),
                "MutualMetrics": json.dumps(
                    getattr(model, "mutual_update_metrics_", {}),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
    if hasattr(model, "branch_oof_fallback_reason_"):
        result.update(
            {
                "BranchOOFFallback": getattr(model, "branch_oof_fallback_reason_", None),
                "BranchOOFMetrics": json.dumps(
                    getattr(model, "branch_oof_metrics_", {}),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
    )
    return result


def is_better_tuning_row(candidate_row, incumbent_row):
    if incumbent_row is None:
        return True
    if candidate_row["mean_val_rmse"] < incumbent_row["mean_val_rmse"]:
        return True
    if np.isclose(candidate_row["mean_val_rmse"], incumbent_row["mean_val_rmse"]):
        return candidate_row["mean_val_mae"] < incumbent_row["mean_val_mae"]
    return False


def summarize_tuning_config(X, y, dataset_name, method_name, config_idx, params, tuning_seeds, verbose=False, stage="refit"):
    seed_metrics = []
    for tuning_seed in tuning_seeds:
        X_train_labeled, y_train_labeled, X_val, y_val, X_unlabeled, _, _ = get_data_splits_with_validation(
            X,
            y,
            random_state=tuning_seed,
        )
        tuning_payload = prepare_processed_payload(
            X_labeled=X_train_labeled,
            y_labeled=y_train_labeled,
            X_unlabeled=X_unlabeled,
            X_val=X_val,
            y_val=y_val,
            X_eval=X_val,
            y_eval=y_val,
        )
        metrics = evaluate_preprocessed_model(
            method_name,
            seed=tuning_seed,
            payload=tuning_payload,
            params=params,
            verbose=verbose,
        )
        seed_metrics.append(metrics)

    rmse_values = [float(m["RMSE"]) for m in seed_metrics]
    mae_values = [float(m["MAE"]) for m in seed_metrics]
    return {
        "dataset": dataset_name,
        "method": method_name,
        "config_index": config_idx,
        "params": params,
        "stage": stage,
        "seed_count": len(tuning_seeds),
        "mean_val_rmse": float(np.mean(rmse_values)),
        "std_val_rmse": float(np.std(rmse_values)),
        "mean_val_mae": float(np.mean(mae_values)),
    }


def tune_method(dataset_name, method_name, grid, verbose=False):
    X, y = load_data(get_dataset_path(dataset_name))
    all_configs = list(iter_grid(grid))
    screening_rows = []

    for config_idx, params in enumerate(all_configs, start=1):
        screening_rows.append(
            summarize_tuning_config(
                X=X,
                y=y,
                dataset_name=dataset_name,
                method_name=method_name,
                config_idx=config_idx,
                params=params,
                tuning_seeds=TUNING_SCREEN_SEEDS,
                verbose=verbose,
                stage="screen",
            )
        )

    screening_rows = sorted(
        screening_rows,
        key=lambda row: (row["mean_val_rmse"], row["mean_val_mae"], row["config_index"]),
    )
    shortlisted = screening_rows[: min(TWO_STAGE_TOP_K, len(screening_rows))]

    default_params = DEFAULT_TUNING_PARAMS.get(method_name)
    if default_params is not None:
        default_row = next(
            (row for row in screening_rows if params_equal(row["params"], default_params)),
            None,
        )
        if default_row is not None and not any(
            params_equal(row["params"], default_row["params"]) for row in shortlisted
        ):
            shortlisted.append(default_row)

    refit_rows = []
    best_row = None
    for row in shortlisted:
        refit_row = summarize_tuning_config(
            X=X,
            y=y,
            dataset_name=dataset_name,
            method_name=method_name,
            config_idx=row["config_index"],
            params=row["params"],
            tuning_seeds=TUNING_SEEDS,
            verbose=verbose,
            stage="refit",
        )
        refit_row["screen_val_rmse"] = row["mean_val_rmse"]
        refit_row["screen_val_mae"] = row["mean_val_mae"]
        refit_rows.append(refit_row)
        if is_better_tuning_row(refit_row, best_row):
            best_row = refit_row

    return best_row, screening_rows + refit_rows


def holm_bonferroni_correction(p_values):
    if not p_values:
        return []

    p_values = np.array(p_values)
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p_vals = p_values[sorted_indices]
    adjusted_p_vals = np.zeros(n)
    prev_adj_p = 0.0

    for i in range(n):
        adjusted = min(1.0, max(prev_adj_p, sorted_p_vals[i] * (n - i)))
        adjusted_p_vals[i] = adjusted
        prev_adj_p = adjusted

    final_adjusted = np.zeros(n)
    final_adjusted[sorted_indices] = adjusted_p_vals
    return final_adjusted.tolist()


def paired_p_values(metric_by_variant, baseline_name):
    baseline_seed_map = {
        row["Seed"]: row["RMSE"]
        for row in metric_by_variant.get(baseline_name, [])
        if not np.isnan(row["RMSE"])
    }

    raw_p_values = []
    variants = []
    for variant, rows in metric_by_variant.items():
        if variant == baseline_name:
            continue
        variant_seed_map = {
            row["Seed"]: row["RMSE"]
            for row in rows
            if not np.isnan(row["RMSE"])
        }
        common_seeds = sorted(set(baseline_seed_map) & set(variant_seed_map))
        if len(common_seeds) < 2:
            continue
        baseline_samples = [baseline_seed_map[seed] for seed in common_seeds]
        variant_samples = [variant_seed_map[seed] for seed in common_seeds]
        _, p_value = stats.ttest_rel(baseline_samples, variant_samples)
        raw_p_values.append(p_value)
        variants.append(variant)

    adjusted = holm_bonferroni_correction(raw_p_values)
    return dict(zip(variants, adjusted))


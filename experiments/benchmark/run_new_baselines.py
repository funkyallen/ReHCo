from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

"""
Standalone benchmark runner for NEW baselines (NODE, FT-Transformer, TabPFN).
Uses the SAME experimental protocol as run_benchmark.py:
  - Same seeds, test/labeled splits, preprocessing pipeline
  - Results are saved to logs/ for easy merging with existing results

Usage:
    python run_new_baselines.py
"""

import warnings
import os
import sys
import datetime
import platform
from collections import defaultdict
import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost as xgb
import glob
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from core.utils import set_seed
from core.runtime_profile import (
    RECOMMENDED_XGB_N_JOBS,
    configure_runtime_profile,
    print_runtime_profile,
)

# Import new baseline methods
from core.node_baseline import NODE
from core.ft_transformer import FTTransformer
from core.tabpfn_baseline import TabPFN

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._discretization")
warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
warnings.filterwarnings("ignore", message=".*Could not find the number of physical cores.*")
RUNTIME_PROFILE = configure_runtime_profile()

# ================= Configuration =================
# MUST match run_benchmark.py for fair comparison
DATA_DIR = str(ROOT_DIR / "data")
SEEDS = [42, 123, 456, 789, 1011]   # Same seeds as main benchmark
TEST_SIZE = 0.50           # Same test size
LABELED_RATIO = 0.20       # Same labeled ratio
VERBOSE = False            # Print per-epoch logs
# ===============================================

class Logger(object):
    """Dual-output logger: writes to both terminal and log file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


from core.preprocess_utils import load_data, preprocess_data

def get_data_splits(X, y, test_size=0.5, labeled_ratio=0.1, random_state=42):
    """
    Split data into labeled, unlabeled, and test sets.
    Identical to run_benchmark.py's implementation for reproducibility.
    """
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
    
    if hasattr(X_train_full, 'iloc'):
        X_labeled = X_train_full.iloc[labeled_idx]
        X_unlabeled = X_train_full.iloc[unlabeled_idx]
    else:
        X_labeled = X_train_full[labeled_idx]
        X_unlabeled = X_train_full[unlabeled_idx]
    
    y_labeled = y_train_full[labeled_idx]
    
    return X_labeled, y_labeled, X_unlabeled, X_test, y_test


def print_repro_info():
    """Print reproducibility information (versions, hardware)."""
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
    print_runtime_profile(RUNTIME_PROFILE)


def run_new_baselines():
    """
    Benchmark NODE, FT-Transformer, and TabPFN under the SAME conditions
    as run_benchmark.py. Results are logged to a separate file for easy merging.
    """
    # --- 1. Setup Logging ---
    timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = str(ROOT_DIR / "results" / "generated" / "new_baselines")
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = os.path.join(log_dir, f"new_baselines_benchmark_{timestamp_str}.log")
    sys.stdout = Logger(log_filename)

    start_time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"New Baselines Benchmark Start Time: {start_time_str}")
    print("=" * 80)
    print_repro_info()
    print("=" * 80)
    
    dataset_paths = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not dataset_paths:
        print(f"No CSV files found in {DATA_DIR}")
        return

    print("New Baselines Benchmark (NODE, FT-Transformer, TabPFN)")
    print(f"Seeds: {SEEDS}")
    print(f"Test Size: {TEST_SIZE}, Labeled Ratio: {LABELED_RATIO}")
    print(f"Datasets: {[os.path.basename(p) for p in dataset_paths]}")
    print("=" * 80)
    
    # Store all results for final summary CSV
    all_results = []
    
    # --- 2. Iterate Datasets ---
    for data_path in dataset_paths:
        dataset_name = os.path.basename(data_path)
        print(f"\nProcessing Dataset: {dataset_name}")
        print("-" * 80)
        
        current_dataset_results = defaultdict(list)
        
        try:
            X, y = load_data(data_path)
            
            # --- 3. Iterate Seeds ---
            for seed in SEEDS:
                if VERBOSE:
                    print(f"\n  [Seed {seed}] Processing...")
                else:
                    sys.stdout.terminal.write(f".")
                    sys.stdout.terminal.flush()

                set_seed(seed)
                
                X_lbl, y_lbl, X_unl, X_test, y_test = get_data_splits(
                    X, y, 
                    test_size=TEST_SIZE, 
                    labeled_ratio=LABELED_RATIO, 
                    random_state=seed
                )
                
                scaler_y = StandardScaler()
                y_lbl_scaled = scaler_y.fit_transform(y_lbl.reshape(-1, 1)).flatten()
                
                # Leakage-free preprocessing
                X_lbl_scaled, X_unl_scaled, X_test_scaled = preprocess_data(X_lbl, X_unl, X_test)
                input_dim = X_lbl_scaled.shape[1]
                
                # XGBoost supervised baseline (for reference comparison)
                xgb_params = {
                    'n_estimators': 100, 'learning_rate': 0.05, 'max_depth': 6,
                    'subsample': 0.8, 'tree_method': "hist", 'n_jobs': RECOMMENDED_XGB_N_JOBS, 'random_state': seed
                }
                
                # --- Define NEW Models ---
                # Format: (Name, ModelObj, Mode, UseScaledY, UseScaledX)
                models = [
                    # XGBoost supervised as a reference anchor
                    ("Supervised XGBoost", 
                     xgb.XGBRegressor(**xgb_params), "supervised", False, False),
                    
                    # New baselines
                    ("NODE",
                     NODE(input_dim=input_dim, epochs=200, lr=1e-3, verbose=VERBOSE, random_state=seed), 
                     "semi", True, True),
                    
                    ("FT-Transformer",
                     FTTransformer(input_dim=input_dim, epochs=100, lr=1e-4, verbose=VERBOSE, random_state=seed), 
                     "semi", True, True),

                    # ("TabPFN",
                    #  TabPFN(verbose=VERBOSE, random_state=seed), 
                    #  "semi", False, True),
                ]
                
                # --- Train & Evaluate ---
                for name, model, mode, use_scaled_y, use_scaled_x in models:
                    start_time = time.time()
                    
                    curr_y_lbl = y_lbl_scaled if use_scaled_y else y_lbl
                    if name == "TabPFN":
                        curr_X_lbl = X_lbl
                        curr_X_unl = X_unl
                        curr_X_test = X_test
                    else:
                        curr_X_lbl = X_lbl_scaled
                        curr_X_unl = X_unl_scaled
                        curr_X_test = X_test_scaled
                    
                    try:
                        if mode == "supervised":
                            model.fit(curr_X_lbl, curr_y_lbl)
                        else:
                            model.fit(curr_X_lbl, curr_y_lbl, curr_X_unl)
                            
                        elapsed = time.time() - start_time
                        y_pred_raw = model.predict(curr_X_test)
                        
                        if use_scaled_y:
                            y_pred = scaler_y.inverse_transform(y_pred_raw.reshape(-1, 1)).flatten()
                        else:
                            y_pred = y_pred_raw
                        
                        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                        r2 = r2_score(y_test, y_pred)
                        mae = mean_absolute_error(y_test, y_pred)
                        current_dataset_results[name].append({
                            "RMSE": rmse, "R2": r2, "MAE": mae, "Time": elapsed
                        })
                        
                    except Exception as e:
                        print(f"\n    [Seed {seed}] {name} Failed: {str(e)}")
                        import traceback
                        traceback.print_exc()

            # --- 4. End of Dataset: Aggregate & Save Summary ---
            print("\n" + "-"*40)
            print(f"Summary for {dataset_name} (over {len(SEEDS)} seeds):")
            
            summary_rows = []
            algo_names = [m[0] for m in models]
            
            for algo in algo_names:
                metrics_list = current_dataset_results.get(algo, [])
                
                rmses = [m["RMSE"] for m in metrics_list if not np.isnan(m["RMSE"])]
                r2s = [m["R2"] for m in metrics_list if not np.isnan(m["R2"])]
                times = [m["Time"] for m in metrics_list if not np.isnan(m["Time"])]
                
                if rmses:
                    mean_rmse, std_rmse = np.mean(rmses), np.std(rmses)
                    mean_r2, std_r2 = np.mean(r2s), np.std(r2s)
                    maes = [m["MAE"] for m in metrics_list if not np.isnan(m["MAE"])]
                    mean_mae, std_mae = np.mean(maes), np.std(maes)
                    mean_time, std_time = np.mean(times), np.std(times)
                    
                    summary_rows.append({
                        "Algorithm": algo,
                        "RMSE": f"{mean_rmse:.4f} ± {std_rmse:.4f}",
                        "R2": f"{mean_r2:.4f} ± {std_r2:.4f}",
                        "MAE": f"{mean_mae:.4f} ± {std_mae:.4f}",
                        "Time": f"{mean_time:.2f}s",
                        "_sort": mean_rmse
                    })
                    
                    # Also save to all_results for CSV export
                    all_results.append({
                        "Dataset": dataset_name,
                        "Algorithm": algo,
                        "R2_mean": mean_r2,
                        "R2_std": std_r2,
                        "RMSE_mean": mean_rmse,
                        "RMSE_std": std_rmse,
                        "MAE_mean": mean_mae,
                        "MAE_std": std_mae,
                        "Time_mean": mean_time
                    })

            # Display Table
            if summary_rows:
                df_summary = pd.DataFrame(summary_rows).sort_values(by="_sort")
                df_summary = df_summary.drop(columns=["_sort"])
                table_str = df_summary.to_string(index=False)
                print(table_str)
            else:
                print("No successful runs for this dataset.")
            print("-" * 40)

        except Exception as e:
            print(f"\nCRITICAL ERROR processing dataset {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    # --- 5. Save aggregated CSV ---
    if all_results:
        csv_path = os.path.join(log_dir, f"new_baselines_results_{timestamp_str}.csv")
        df_all = pd.DataFrame(all_results)
        df_all.to_csv(csv_path, index=False)
        print(f"\nAggregated CSV saved to: {csv_path}")
    
    completion_time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\nBenchmark Completed Time: {completion_time_str}")
    print(f"Global Log saved to: {log_filename}")


if __name__ == "__main__":
    run_new_baselines()






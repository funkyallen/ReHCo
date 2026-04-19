from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from core.preprocess_utils import load_data, preprocess_data
from core.rehco import ReHCo
from core.utils import set_seed

OUTPUT_DIR = str(ROOT_DIR / "results" / "generated" / "confirmation_bias")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_confirmation_bias_experiment(seed=42):
    datasets = ['California_Housing', 'Elevators', 'Pol', 'Ailerons']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, dataset_name in enumerate(datasets):
        print(f"\n=======================================================")
        print(f"Running Confirmation Bias Experiment on {dataset_name} (Seed {seed})")
        print(f"=======================================================\n")
        
        # --- 1. Load and Prepare Data ---
        set_seed(seed)
        
        dataset_path = os.path.join(ROOT_DIR, "data", f"{dataset_name}.csv")
        if not os.path.exists(dataset_path):
            print(f"Dataset {dataset_name} not found at {dataset_path}. Skipping.")
            continue
            
        X_raw, y_raw = load_data(dataset_path)
        
        X_train_pool_raw, X_test_raw, y_train_pool, y_test = train_test_split(
            X_raw, y_raw, test_size=0.5, random_state=seed
        )
        
        labels_ratio = 0.2 
        X_L_raw, X_U_raw, y_L, y_U = train_test_split(
            X_train_pool_raw, y_train_pool, train_size=labels_ratio, random_state=seed
        )
        
        X_L, X_U, X_test = preprocess_data(X_L_raw, X_U_raw, X_test_raw)
        
        print(f"Labeled samples: {len(X_L)}, Unlabeled samples: {len(X_U)}")

        # --- 2. Train Full ReHCo (With Tracking) ---
        print("\nTraining Full ReHCo (Heterogeneous + Uncertainty Gating)...")
        model_rehco = ReHCo(
            use_mutual_update=True,
            epochs=100,
            random_state=seed,
            track_pseudo_error=True 
        )
        model_rehco.fit(X_L, y_L, X_U, y_unlabeled=y_U) 
        
        print("Full ReHCo Evaluation (Test MAE):", mean_absolute_error(y_test, model_rehco.predict(X_test)))

        # --- 3. Run Homogeneous Baseline (Ablation) ---
        print("\nTraining Homogeneous Baseline (Forceful Pseudo-Labeling without Gating)...")
        
        model_homo = ReHCo(
            use_mutual_update=True,
            epochs=100,
            random_state=seed,
            conf_percentile=100, # FORCE ALL LABELS INTO UPDATE -> No gating
            track_pseudo_error=True
        )
        model_homo.fit(X_L, y_L, X_U, y_unlabeled=y_U)
        print("Homogeneous Baseline (Test MAE):", mean_absolute_error(y_test, model_homo.predict(X_test)))

        # --- 4. Plotting Subplot ---
        epochs_rehco = model_rehco.history_epochs
        error_rehco = model_rehco.history_pseudo_error
        
        epochs_ungated = model_homo.history_epochs
        error_ungated = model_homo.history_pseudo_error

        ax = axes[idx]
        ax.plot(epochs_ungated, error_ungated, 
                 color='#d62728', marker='s', linestyle='--', linewidth=2.5, markersize=6,
                 label='Homogeneous Baseline (No Gating)')
                 
        ax.plot(epochs_rehco, error_rehco, 
                 color='#1f77b4', marker='o', linestyle='-', linewidth=2.5, markersize=6,
                 label='ReHCo (Asymmetric Mutual Update w/ IQR Gating)')

        ax.set_title(dataset_name.replace('_', ' '), fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Mutual Update Iterations (Epochs)', fontsize=12)
        ax.set_ylabel('MAE of Injected Pseudo-Labels', fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.7)
        if idx == 0:
            ax.legend(fontsize=10, loc='upper left')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=11)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, 'confirmation_bias_dynamics.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to '{plot_path}'.")
    
if __name__ == '__main__':
    run_confirmation_bias_experiment()




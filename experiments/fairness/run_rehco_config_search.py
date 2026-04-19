from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import json
import os
import sys

import pandas as pd

from experiments.shared.rewrite_experiment_utils import (
    FAIRNESS_DATASETS,
    FAIRNESS_GRIDS,
    REHCO_FIXED_INTERACTION_PARAMS,
    TUNED_PROTOCOL_NAME,
    Logger,
    get_effective_logged_params,
    format_params,
    print_repro_info,
    timestamp_now,
    tune_method,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run ReHCo model-only config search with fixed interaction defaults.")
    parser.add_argument("--datasets", nargs="*", default=FAIRNESS_DATASETS)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "fairness_search"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run_rehco_config_search():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"rehco_config_search_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"rehco_config_search_results_{timestamp}{suffix}.csv")
    json_path = os.path.join(args.log_dir, f"rehco_frozen_configs_{timestamp}{suffix}.json")
    sys.stdout = Logger(log_path)

    print(f"ReHCo Config Search Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Protocol: {TUNED_PROTOCOL_NAME}")
    print("  - ReHCo Interaction Params: fixed")
    print(f"    - unlabeled_weight_ratio: {REHCO_FIXED_INTERACTION_PARAMS['unlabeled_weight_ratio']}")
    print(f"    - adversarial_weight: {REHCO_FIXED_INTERACTION_PARAMS['adversarial_weight']}")
    print(f"  - Search Space: {FAIRNESS_GRIDS['ReHCo']}")
    print("=" * 100)

    tuning_rows_all = []
    selected_configs = {}

    for dataset_name in args.datasets:
        print(f"\nTuning Dataset: {dataset_name}")
        print("-" * 100)
        best_row, tuning_rows = tune_method(
            dataset_name=dataset_name,
            method_name="ReHCo",
            grid=FAIRNESS_GRIDS["ReHCo"],
            verbose=args.verbose,
        )

        for row in tuning_rows:
            record = {
                "dataset": row["dataset"],
                "method": row["method"],
                "config_index": row["config_index"],
                "params": format_params(row["params"]),
                "mean_val_rmse": row["mean_val_rmse"],
                "std_val_rmse": row["std_val_rmse"],
                "mean_val_mae": row["mean_val_mae"],
            }
            tuning_rows_all.append(record)
            print(
                "  "
                f"Config {row['config_index']:02d} | params={record['params']} | "
                f"val_RMSE={row['mean_val_rmse']:.4f} +/- {row['std_val_rmse']:.4f} | "
                f"val_MAE={row['mean_val_mae']:.4f}"
            )

        selected_configs[dataset_name] = {"ReHCo": best_row["params"]}
        print(
            f"  Selected -> params={format_params(get_effective_logged_params('ReHCo', best_row['params']))} | "
            f"best_val_RMSE={best_row['mean_val_rmse']:.4f} | "
            f"best_val_MAE={best_row['mean_val_mae']:.4f}"
        )
        pd.DataFrame(tuning_rows_all).to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(selected_configs, f, ensure_ascii=False, indent=2)
        print("-" * 100)

    print("\n" + "=" * 100)
    print("FROZEN REHCO CONFIGS")
    print("=" * 100)
    print(json.dumps(selected_configs, ensure_ascii=False, indent=2))
    print(f"\nTuning CSV saved to: {csv_path}")
    print(f"Frozen config JSON saved to: {json_path}")
    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_rehco_config_search()

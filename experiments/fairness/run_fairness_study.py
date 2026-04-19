from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    REHCO_FIXED_INTERACTION_PARAMS,
    TUNED_PROTOCOL_NAME,
    DEFAULT_SEEDS,
    FAIRNESS_DATASETS,
    FAIRNESS_GRIDS,
    FAIRNESS_METHODS,
    LABELED_RATIO,
    Logger,
    TEST_SIZE,
    VALIDATION_RATIO,
    format_params,
    get_effective_logged_params,
    load_data,
    get_data_splits_with_validation,
    load_frozen_configs,
    prepare_processed_payload,
    resolve_frozen_params,
    evaluate_preprocessed_model,
    print_repro_info,
    timestamp_now,
    tune_method,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run tuned fairness sanity-check experiments.")
    parser.add_argument("--datasets", nargs="*", default=FAIRNESS_DATASETS)
    parser.add_argument("--methods", nargs="*", default=FAIRNESS_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "fairness"))
    parser.add_argument("--config-json", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run_fairness_study():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"fairness_study_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"fairness_study_results_{timestamp}{suffix}.csv")
    tuning_csv_path = os.path.join(args.log_dir, f"fairness_study_tuning_{timestamp}{suffix}.csv")
    config_json_path = os.path.join(args.log_dir, f"fairness_study_configs_{timestamp}{suffix}.json")
    sys.stdout = Logger(log_path)
    config_json_candidate = args.config_json
    frozen_configs = load_frozen_configs(config_json_candidate) if config_json_candidate else {}

    print(f"Fairness Study Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Data Directory: {DATA_DIR}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Methods: {args.methods}")
    print(f"  - Seeds: {args.seeds}")
    print(f"  - Test Size: {TEST_SIZE}")
    print(f"  - Labeled Ratio: {LABELED_RATIO}")
    print(f"  - Protocol: {TUNED_PROTOCOL_NAME}")
    print(f"  - Validation Ratio (within labeled pool): {VALIDATION_RATIO:.2f}")
    print("  - ReHCo Interaction Params: fixed")
    print(f"    - unlabeled_weight_ratio: {REHCO_FIXED_INTERACTION_PARAMS['unlabeled_weight_ratio']}")
    print(f"    - adversarial_weight: {REHCO_FIXED_INTERACTION_PARAMS['adversarial_weight']}")
    print(f"  - Frozen Config JSON: {config_json_candidate if config_json_candidate else '(none)'}")
    print("  - Search Spaces:")
    for method in args.methods:
        print(f"    - {method}: {FAIRNESS_GRIDS[method]}")
    print("=" * 100)

    all_rows = []
    tuning_rows_all = []
    selected_configs = {}
    selected_rows = {}

    for dataset_name in args.datasets:
        print(f"\nTuning Dataset: {dataset_name}")
        print("-" * 100)
        selected_configs[dataset_name] = {}
        selected_rows[dataset_name] = {}

        for method_name in args.methods:
            print(f"Method: {method_name}")
            frozen_params = resolve_frozen_params(frozen_configs, dataset_name, method_name)
            if frozen_params:
                best_row = {
                    "dataset": dataset_name,
                    "method": method_name,
                    "config_index": 0,
                    "params": frozen_params,
                    "mean_val_rmse": np.nan,
                    "std_val_rmse": np.nan,
                    "mean_val_mae": np.nan,
                }
                tuning_rows = []
                print(f"  Reusing frozen config -> params={format_params(frozen_params)}")
            else:
                best_row, tuning_rows = tune_method(
                    dataset_name=dataset_name,
                    method_name=method_name,
                    grid=FAIRNESS_GRIDS[method_name],
                    verbose=args.verbose,
                )

            for row in tuning_rows:
                tuning_rows_all.append(
                    {
                        "dataset": row["dataset"],
                        "method": row["method"],
                        "config_index": row["config_index"],
                        "params": format_params(row["params"]),
                        "mean_val_rmse": row["mean_val_rmse"],
                        "std_val_rmse": row["std_val_rmse"],
                        "mean_val_mae": row["mean_val_mae"],
                    }
                )
                print(
                    "  "
                    f"Config {row['config_index']:02d} | params={format_params(row['params'])} | "
                    f"val_RMSE={row['mean_val_rmse']:.4f} +/- {row['std_val_rmse']:.4f} | "
                    f"val_MAE={row['mean_val_mae']:.4f}"
                )
            pd.DataFrame(tuning_rows_all).to_csv(tuning_csv_path, index=False)

            selected_configs[dataset_name][method_name] = best_row["params"]
            selected_rows[dataset_name][method_name] = best_row
            with open(config_json_path, "w", encoding="utf-8") as f:
                json.dump(selected_configs, f, ensure_ascii=False, indent=2)
            print(
                f"  Selected -> params={format_params(best_row['params'])} | "
                f"best_val_RMSE={best_row['mean_val_rmse']:.4f} | "
                f"best_val_MAE={best_row['mean_val_mae']:.4f}"
            )
        print("-" * 100)

    print("\n" + "=" * 100)
    print("Frozen Best Configurations")
    print("=" * 100)
    for dataset_name, method_map in selected_configs.items():
        print(f"{dataset_name}:")
        for method_name, params in method_map.items():
            print(f"  - {method_name}: {format_params(params)}")

    for dataset_name in args.datasets:
        print(f"\nProcessing Dataset: {dataset_name}")
        print("-" * 100)

        X, y = load_data(os.path.join(DATA_DIR, dataset_name))
        dataset_metrics = defaultdict(list)

        for seed in args.seeds:
            sys.stdout.terminal.write(".")
            sys.stdout.terminal.flush()

            X_train_labeled, y_train_labeled, X_val, y_val, X_unlabeled, X_test, y_test = get_data_splits_with_validation(
                X,
                y,
                test_size=TEST_SIZE,
                labeled_ratio=LABELED_RATIO,
                random_state=seed,
            )
            payload = prepare_processed_payload(
                X_labeled=X_train_labeled,
                y_labeled=y_train_labeled,
                X_unlabeled=X_unlabeled,
                X_val=X_val,
                y_val=y_val,
                X_eval=X_test,
                y_eval=y_test,
            )

            for method_name in args.methods:
                params = selected_configs[dataset_name][method_name]
                try:
                    metrics = evaluate_preprocessed_model(
                        model_name=method_name,
                        seed=seed,
                        payload=payload,
                        params=params,
                        verbose=args.verbose,
                    )
                    metrics["Seed"] = seed
                    dataset_metrics[method_name].append(metrics)
                except Exception as exc:
                    print(f"\n  [Seed {seed}] {method_name} failed: {exc}")
                    dataset_metrics[method_name].append(
                        {
                            "Seed": seed,
                            "RMSE": np.nan,
                            "R2": np.nan,
                            "MAE": np.nan,
                            "Time": np.nan,
                        }
                    )

        print("\n" + "-" * 40)
        print(f"Summary for {dataset_name} (over {len(args.seeds)} seeds):")
        summary_rows = []

        for method_name in args.methods:
            rows = dataset_metrics[method_name]
            rmses = [row["RMSE"] for row in rows if not np.isnan(row["RMSE"])]
            r2s = [row["R2"] for row in rows if not np.isnan(row["R2"])]
            maes = [row["MAE"] for row in rows if not np.isnan(row["MAE"])]
            times = [row["Time"] for row in rows if not np.isnan(row["Time"])]

            if not rmses:
                continue

            mean_rmse, std_rmse = np.mean(rmses), np.std(rmses)
            mean_r2, std_r2 = np.mean(r2s), np.std(r2s)
            mean_mae, std_mae = np.mean(maes), np.std(maes)
            mean_time, std_time = np.mean(times), np.std(times)
            best_row = selected_rows[dataset_name][method_name]

            summary_rows.append(
                {
                    "Method": method_name,
                    "BestParams": format_params(
                        get_effective_logged_params(method_name, selected_configs[dataset_name][method_name])
                    ),
                    "RMSE": f"{mean_rmse:.4f} +/- {std_rmse:.4f}",
                    "R2": f"{mean_r2:.4f} +/- {std_r2:.4f}",
                    "MAE": f"{mean_mae:.4f} +/- {std_mae:.4f}",
                    "Time": f"{mean_time:.2f}s",
                    "_sort_key": mean_rmse,
                }
            )

            all_rows.append(
                {
                    "Dataset": dataset_name,
                    "Method": method_name,
                    "Protocol": TUNED_PROTOCOL_NAME,
                    "ConfigSource": "tuned_model_only" if not config_json_candidate else "external_frozen",
                    "BestParams": format_params(
                        get_effective_logged_params(method_name, selected_configs[dataset_name][method_name])
                    ),
                    "TuningValRMSE": best_row.get("mean_val_rmse", np.nan),
                    "TuningValRMSEStd": best_row.get("std_val_rmse", np.nan),
                    "TuningValMAE": best_row.get("mean_val_mae", np.nan),
                    "RMSE_mean": mean_rmse,
                    "RMSE_std": std_rmse,
                    "R2_mean": mean_r2,
                    "R2_std": std_r2,
                    "MAE_mean": mean_mae,
                    "MAE_std": std_mae,
                    "Time_mean": mean_time,
                    "Time_std": std_time,
                }
            )

        if summary_rows:
            df_summary = pd.DataFrame(summary_rows).sort_values(by="_sort_key").drop(columns=["_sort_key"])
            print(df_summary.to_string(index=False))
        if all_rows:
            pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Method"]).to_csv(csv_path, index=False)
        print("-" * 40)

    if all_rows:
        df_results = pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Method"])
        df_results.to_csv(csv_path, index=False)
        print("\n" + "=" * 100)
        print("FINAL FAIRNESS STUDY RESULTS")
        print("=" * 100)
        print(df_results.to_string(index=False))
        print(f"\nResults CSV saved to: {csv_path}")
        print(f"Tuning CSV saved to: {tuning_csv_path}")
        print(f"Frozen config JSON saved to: {config_json_path}")

    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_fairness_study()


from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import xgboost as xgb

from core.rehco import ReHCo
from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    DEFAULT_SEEDS,
    FAIRNESS_DATASETS,
    LABELED_RATIO,
    Logger,
    TEST_SIZE,
    VALIDATION_RATIO,
    build_xgb_params,
    evaluate_preprocessed_model,
    get_data_splits_with_validation,
    load_data,
    prepare_processed_payload,
    print_repro_info,
    timestamp_now,
)


PILOT_METHODS = [
    "ReHCo (Validation-Guided)",
    "ReHCo (Heuristic Gate)",
    "Heterogeneous w/o Gate",
    "Supervised XGBoost",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Pilot study for validation-guided ReHCo variants.")
    parser.add_argument("--datasets", nargs="*", default=FAIRNESS_DATASETS)
    parser.add_argument("--methods", nargs="*", default=PILOT_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS[:3])
    parser.add_argument("--labeled-ratio", type=float, default=LABELED_RATIO)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "pilots" / "validation_guided"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def build_pilot_method(method_name, seed, input_dim, params=None, verbose=False):
    params = dict(params or {})
    if method_name == "ReHCo (Validation-Guided)":
        return (
            ReHCo(
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                use_validation_guidance=True,
                **params,
            ),
            "semi",
            False,
        )
    if method_name == "ReHCo (Heuristic Gate)":
        return (
            ReHCo(
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                use_validation_guidance=False,
                **params,
            ),
            "semi",
            False,
        )
    if method_name == "Heterogeneous w/o Gate":
        return (
            ReHCo(
                random_state=seed,
                verbose=verbose,
                standardize_input=False,
                use_validation_guidance=True,
                use_reliability_gate=False,
                **params,
            ),
            "semi",
            False,
        )
    if method_name == "Supervised XGBoost":
        return xgb.XGBRegressor(**build_xgb_params(seed)), "supervised", False
    raise ValueError(f"Unsupported pilot method: {method_name}")


def run_validation_guided_pilot():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"validation_guided_pilot_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"validation_guided_pilot_results_{timestamp}{suffix}.csv")
    sys.stdout = Logger(log_path)

    print(f"Validation-Guided Pilot Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Methods: {args.methods}")
    print(f"  - Seeds: {args.seeds}")
    print(f"  - Test Size: {TEST_SIZE}")
    print(f"  - Labeled Ratio: {args.labeled_ratio}")
    print(f"  - Validation Ratio (within labeled pool): {VALIDATION_RATIO}")
    print("=" * 100)

    all_rows = []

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
                labeled_ratio=args.labeled_ratio,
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
                metrics = evaluate_preprocessed_model(
                    model_name=method_name,
                    seed=seed,
                    payload=payload,
                    params=None,
                    verbose=args.verbose,
                    builder=build_pilot_method,
                )
                metrics["Seed"] = seed
                dataset_metrics[method_name].append(metrics)

        print("\n" + "-" * 50)
        print(f"Pilot Summary for {dataset_name}:")
        summary_rows = []
        for method_name in args.methods:
            rows = dataset_metrics[method_name]
            rmses = [row["RMSE"] for row in rows]
            r2s = [row["R2"] for row in rows]
            maes = [row["MAE"] for row in rows]
            times = [row["Time"] for row in rows]
            fusion_modes = [row.get("FusionEffectiveMode", "") for row in rows if row.get("FusionEffectiveMode")]

            mean_rmse, std_rmse = np.mean(rmses), np.std(rmses)
            mean_r2, std_r2 = np.mean(r2s), np.std(r2s)
            mean_mae, std_mae = np.mean(maes), np.std(maes)
            mean_time = np.mean(times)

            summary_rows.append(
                {
                    "Method": method_name,
                    "RMSE": f"{mean_rmse:.4f} +/- {std_rmse:.4f}",
                    "R2": f"{mean_r2:.4f} +/- {std_r2:.4f}",
                    "MAE": f"{mean_mae:.4f} +/- {std_mae:.4f}",
                    "Time": f"{mean_time:.2f}s",
                    "FusionMode": fusion_modes[0] if fusion_modes else "-",
                    "_sort_key": mean_rmse,
                }
            )
            all_rows.append(
                {
                    "Dataset": dataset_name,
                    "Method": method_name,
                    "RMSE_mean": mean_rmse,
                    "RMSE_std": std_rmse,
                    "R2_mean": mean_r2,
                    "R2_std": std_r2,
                    "MAE_mean": mean_mae,
                    "MAE_std": std_mae,
                    "Time_mean": mean_time,
                    "FusionMode": fusion_modes[0] if fusion_modes else "",
                }
            )

        df_summary = pd.DataFrame(summary_rows).sort_values(by="_sort_key").drop(columns=["_sort_key"])
        print(df_summary.to_string(index=False))
        pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Method"]).to_csv(csv_path, index=False)
        print("-" * 50)

    print("\n" + "=" * 100)
    print("FINAL VALIDATION-GUIDED PILOT RESULTS")
    print("=" * 100)
    df_results = pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Method"])
    print(df_results.to_string(index=False))
    print(f"\nResults CSV saved to: {csv_path}")
    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_validation_guided_pilot()


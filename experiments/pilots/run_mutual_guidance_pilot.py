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

from core.rehco import ReHCo
from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    DEFAULT_PROTOCOL_NAME,
    FAIRNESS_DATASETS,
    REHCO_FIXED_INTERACTION_PARAMS,
    REHCO_FIXED_CALIBRATION_PARAMS,
    LABELED_RATIO,
    Logger,
    TEST_SIZE,
    VALIDATION_RATIO,
    build_rehco_params,
    evaluate_preprocessed_model,
    format_params,
    get_data_splits_with_validation,
    load_data,
    prepare_processed_payload,
    print_repro_info,
    timestamp_now,
)


PILOT_METHODS = [
    "ReHCo (Fixed Mutual Update)",
    "ReHCo (Validation-Guided Mutual Update)",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run a pilot comparing fixed vs validation-guided mutual update.")
    parser.add_argument("--datasets", nargs="*", default=FAIRNESS_DATASETS)
    parser.add_argument("--methods", nargs="*", default=PILOT_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 456])
    parser.add_argument(
        "--guided-shrinkage",
        type=float,
        default=REHCO_FIXED_CALIBRATION_PARAMS["mutual_update_shrinkage"],
    )
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "pilots" / "mutual_guidance"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def pilot_logged_params(method_name, guided_shrinkage):
    logged = dict(REHCO_FIXED_INTERACTION_PARAMS)
    logged.update(
        {
            "fusion_mode": REHCO_FIXED_CALIBRATION_PARAMS["fusion_mode"],
            "reliability_blend": REHCO_FIXED_CALIBRATION_PARAMS["reliability_blend"],
            "reliability_shrinkage": REHCO_FIXED_CALIBRATION_PARAMS["reliability_shrinkage"],
            "mutual_update_shrinkage": guided_shrinkage,
            "use_validation_mutual_guidance": method_name == "ReHCo (Validation-Guided Mutual Update)",
        }
    )
    return logged


def run_mutual_guidance_pilot():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"mutual_guidance_pilot_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"mutual_guidance_pilot_results_{timestamp}{suffix}.csv")
    sys.stdout = Logger(log_path)

    print(f"Mutual Guidance Pilot Start Time: {timestamp}")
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
    print(f"  - Protocol: {DEFAULT_PROTOCOL_NAME}")
    print(f"  - Validation Ratio (within labeled pool): {VALIDATION_RATIO:.2f}")
    print(f"  - Fixed Interaction Params: {REHCO_FIXED_INTERACTION_PARAMS}")
    print(f"  - Fixed Calibration Params: {REHCO_FIXED_CALIBRATION_PARAMS}")
    print(f"  - Guided Mutual Shrinkage Override: {args.guided_shrinkage}")
    print("=" * 100)

    def build_pilot_method(method_name, seed, input_dim, params=None, verbose=False):
        params = params or {}
        rehco_params = build_rehco_params(seed, params)

        if method_name == "ReHCo (Fixed Mutual Update)":
            rehco_params["use_validation_mutual_guidance"] = False
        elif method_name == "ReHCo (Validation-Guided Mutual Update)":
            rehco_params["use_validation_mutual_guidance"] = True
            rehco_params["mutual_update_shrinkage"] = args.guided_shrinkage
        else:
            raise ValueError(f"Unsupported pilot method: {method_name}")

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
                metrics = evaluate_preprocessed_model(
                    model_name=method_name,
                    seed=seed,
                    payload=payload,
                    params={},
                    verbose=args.verbose,
                    builder=build_pilot_method,
                )
                metrics["Seed"] = seed
                dataset_metrics[method_name].append(metrics)

        print("\n" + "-" * 50)
        print(f"Summary for {dataset_name}:")
        summary_rows = []

        for method_name in args.methods:
            rows = dataset_metrics[method_name]
            rmses = [row["RMSE"] for row in rows if not np.isnan(row["RMSE"])]
            r2s = [row["R2"] for row in rows if not np.isnan(row["R2"])]
            maes = [row["MAE"] for row in rows if not np.isnan(row["MAE"])]
            times = [row["Time"] for row in rows if not np.isnan(row["Time"])]
            alphas = [row.get("MutualBlendAlpha", np.nan) for row in rows if not np.isnan(row.get("MutualBlendAlpha", np.nan))]
            nn_scales = [row.get("MutualNnToXgbScale", np.nan) for row in rows if not np.isnan(row.get("MutualNnToXgbScale", np.nan))]
            xgb_scales = [row.get("MutualXgbToNnScale", np.nan) for row in rows if not np.isnan(row.get("MutualXgbToNnScale", np.nan))]
            fallbacks = sorted({row.get("MutualFallback", "") for row in rows if row.get("MutualFallback", "")})

            if not rmses:
                continue

            mean_rmse, std_rmse = np.mean(rmses), np.std(rmses)
            mean_r2, std_r2 = np.mean(r2s), np.std(r2s)
            mean_mae, std_mae = np.mean(maes), np.std(maes)
            mean_time, std_time = np.mean(times), np.std(times)
            mean_alpha = np.mean(alphas) if alphas else np.nan
            mean_nn_scale = np.mean(nn_scales) if nn_scales else np.nan
            mean_xgb_scale = np.mean(xgb_scales) if xgb_scales else np.nan
            fallback_str = "|".join(fallbacks)

            summary_rows.append(
                {
                    "Method": method_name,
                    "RMSE": f"{mean_rmse:.4f} +/- {std_rmse:.4f}",
                    "R2": f"{mean_r2:.4f} +/- {std_r2:.4f}",
                    "MAE": f"{mean_mae:.4f} +/- {std_mae:.4f}",
                    "MutualAlpha": f"{mean_alpha:.4f}",
                    "NN->XGB": f"{mean_nn_scale:.4f}",
                    "XGB->NN": f"{mean_xgb_scale:.4f}",
                    "Fallback": fallback_str,
                    "_sort_key": mean_rmse,
                }
            )

            all_rows.append(
                {
                    "Dataset": dataset_name,
                    "Method": method_name,
                    "Protocol": DEFAULT_PROTOCOL_NAME,
                    "ConfigSource": "fixed_default",
                    "BestParams": format_params(pilot_logged_params(method_name, args.guided_shrinkage)),
                    "RMSE_mean": mean_rmse,
                    "RMSE_std": std_rmse,
                    "R2_mean": mean_r2,
                    "R2_std": std_r2,
                    "MAE_mean": mean_mae,
                    "MAE_std": std_mae,
                    "Time_mean": mean_time,
                    "Time_std": std_time,
                    "MutualBlendAlpha_mean": mean_alpha,
                    "MutualNnToXgbScale_mean": mean_nn_scale,
                    "MutualXgbToNnScale_mean": mean_xgb_scale,
                    "MutualFallback": fallback_str,
                }
            )

        if summary_rows:
            df_summary = pd.DataFrame(summary_rows).sort_values(by="_sort_key").drop(columns=["_sort_key"])
            print(df_summary.to_string(index=False))
        if all_rows:
            pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Method"]).to_csv(csv_path, index=False)
        print("-" * 50)

    if all_rows:
        df_results = pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Method"])
        print("\n" + "=" * 100)
        print("FINAL MUTUAL GUIDANCE PILOT RESULTS")
        print("=" * 100)
        print(df_results.to_string(index=False))
        print(f"\nResults CSV saved to: {csv_path}")

    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_mutual_guidance_pilot()






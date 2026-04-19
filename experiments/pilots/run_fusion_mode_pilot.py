from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from core.rehco import ReHCo
from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    DEFAULT_PROTOCOL_NAME,
    FAIRNESS_DATASETS,
    REHCO_FIXED_CALIBRATION_PARAMS,
    REHCO_FIXED_INTERACTION_PARAMS,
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


FUSION_METHODS = [
    "ReHCo (Static Equal)",
    "ReHCo (Global Alpha)",
]

FUSION_MODE_MAP = {
    "ReHCo (Static Equal)": "static_equal",
    "ReHCo (Global Alpha)": "global_alpha",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run a pilot comparing final fusion modes for ReHCo.")
    parser.add_argument("--datasets", nargs="*", default=FAIRNESS_DATASETS)
    parser.add_argument("--methods", nargs="*", default=FUSION_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 456])
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "pilots" / "fusion_mode"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def fusion_logged_params(method_name):
    logged = dict(REHCO_FIXED_INTERACTION_PARAMS)
    logged.update(
        {
            "fusion_mode": FUSION_MODE_MAP[method_name],
            "reliability_blend": REHCO_FIXED_CALIBRATION_PARAMS["reliability_blend"],
            "reliability_shrinkage": REHCO_FIXED_CALIBRATION_PARAMS["reliability_shrinkage"],
            "mutual_update_shrinkage": REHCO_FIXED_CALIBRATION_PARAMS["mutual_update_shrinkage"],
            "use_validation_guidance": True,
            "use_validation_mutual_guidance": True,
        }
    )
    return logged


def run_fusion_mode_pilot():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"fusion_mode_pilot_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"fusion_mode_pilot_results_{timestamp}{suffix}.csv")
    sys.stdout = Logger(log_path)

    print(f"Fusion Mode Pilot Start Time: {timestamp}")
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
    print("=" * 100)

    def build_fusion_method(method_name, seed, input_dim, params=None, verbose=False):
        params = params or {}
        rehco_params = build_rehco_params(seed, params)
        rehco_params["fusion_mode"] = FUSION_MODE_MAP[method_name]
        rehco_params["use_validation_guidance"] = True
        rehco_params["use_validation_mutual_guidance"] = True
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
                    builder=build_fusion_method,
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
            alphas = [row.get("FusionAlpha", np.nan) for row in rows if not np.isnan(row.get("FusionAlpha", np.nan))]
            effects = Counter(row.get("FusionEffectiveMode", "") for row in rows)
            fallbacks = Counter(row.get("FusionFallback", "") for row in rows)

            if not rmses:
                continue

            mean_rmse, std_rmse = np.mean(rmses), np.std(rmses)
            mean_r2, std_r2 = np.mean(r2s), np.std(r2s)
            mean_mae, std_mae = np.mean(maes), np.std(maes)
            mean_time, std_time = np.mean(times), np.std(times)
            mean_alpha = np.mean(alphas) if alphas else np.nan
            effect_str = "|".join(f"{k}:{v}" for k, v in sorted(effects.items()) if k)
            fallback_str = "|".join(f"{k}:{v}" for k, v in sorted(fallbacks.items()) if k)

            summary_rows.append(
                {
                    "Method": method_name,
                    "RMSE": f"{mean_rmse:.4f} +/- {std_rmse:.4f}",
                    "R2": f"{mean_r2:.4f} +/- {std_r2:.4f}",
                    "MAE": f"{mean_mae:.4f} +/- {std_mae:.4f}",
                    "Alpha": f"{mean_alpha:.4f}",
                    "Effective": effect_str,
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
                    "BestParams": format_params(fusion_logged_params(method_name)),
                    "RMSE_mean": mean_rmse,
                    "RMSE_std": std_rmse,
                    "R2_mean": mean_r2,
                    "R2_std": std_r2,
                    "MAE_mean": mean_mae,
                    "MAE_std": std_mae,
                    "Time_mean": mean_time,
                    "Time_std": std_time,
                    "FusionAlpha_mean": mean_alpha,
                    "FusionEffectiveSummary": effect_str,
                    "FusionFallbackSummary": fallback_str,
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
        print("FINAL FUSION MODE PILOT RESULTS")
        print("=" * 100)
        print(df_results.to_string(index=False))
        print(f"\nResults CSV saved to: {csv_path}")

    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_fusion_mode_pilot()






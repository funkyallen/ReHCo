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

from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    DEFAULT_PROTOCOL_NAME,
    DEFAULT_SEEDS,
    REHCO_FIXED_INTERACTION_PARAMS,
    LABELED_RATIO,
    Logger,
    MECHANISM_DATASETS,
    MECHANISM_VARIANTS,
    TEST_SIZE,
    build_mechanism_variant,
    evaluate_model,
    evaluate_preprocessed_model,
    format_params,
    get_effective_logged_params,
    get_data_splits,
    load_data,
    load_frozen_configs,
    paired_p_values,
    prepare_processed_payload,
    print_repro_info,
    resolve_frozen_params,
    timestamp_now,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run directional mechanism ablation for ReHCo.")
    parser.add_argument("--datasets", nargs="*", default=MECHANISM_DATASETS)
    parser.add_argument("--variants", nargs="*", default=MECHANISM_VARIANTS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "mechanism_ablation"))
    parser.add_argument("--config-json", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run_mechanism_ablation():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"mechanism_ablation_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"mechanism_ablation_results_{timestamp}{suffix}.csv")
    sys.stdout = Logger(log_path)
    config_json_candidate = args.config_json
    frozen_configs = load_frozen_configs(config_json_candidate) if config_json_candidate else {}

    print(f"Mechanism Ablation Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Data Directory: {DATA_DIR}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Variants: {args.variants}")
    print(f"  - Seeds: {args.seeds}")
    print(f"  - Test Size: {TEST_SIZE}")
    print(f"  - Labeled Ratio: {LABELED_RATIO}")
    print(f"  - Protocol: {DEFAULT_PROTOCOL_NAME}")
    print("  - Validation Split: none")
    print("  - ReHCo Interaction Params: fixed")
    print(f"    - unlabeled_weight_ratio: {REHCO_FIXED_INTERACTION_PARAMS['unlabeled_weight_ratio']}")
    print(f"    - adversarial_weight: {REHCO_FIXED_INTERACTION_PARAMS['adversarial_weight']}")
    print(f"  - Significance Baseline: ReHCo (Full)")
    print(f"  - Frozen Config JSON: {config_json_candidate if config_json_candidate else '(none)'}")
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

            X_train_labeled, y_train_labeled, X_unlabeled, X_test, y_test = get_data_splits(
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
                X_eval=X_test,
                y_eval=y_test,
            )

            for variant_name in args.variants:
                params = resolve_frozen_params(frozen_configs, dataset_name, variant_name)
                try:
                    metrics = evaluate_preprocessed_model(
                        model_name=variant_name,
                        seed=seed,
                        payload=payload,
                        params=params,
                        verbose=args.verbose,
                        builder=build_mechanism_variant,
                    )
                    metrics["Seed"] = seed
                    dataset_metrics[variant_name].append(metrics)
                except Exception as exc:
                    print(f"\n  [Seed {seed}] {variant_name} failed: {exc}")
                    dataset_metrics[variant_name].append(
                        {
                            "Seed": seed,
                            "RMSE": np.nan,
                            "R2": np.nan,
                            "MAE": np.nan,
                            "Time": np.nan,
                        }
                    )

        adj_p_map = paired_p_values(dataset_metrics, "ReHCo (Full)")

        print("\n" + "-" * 100)
        print(f"Ablation Summary for {dataset_name} (sorted by RMSE):")
        summary_rows = []

        for variant_name in args.variants:
            rows = dataset_metrics[variant_name]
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

            if variant_name == "ReHCo (Full)":
                p_value = "(Ref)"
            elif variant_name in adj_p_map:
                p_value = f"{adj_p_map[variant_name]:.4f}"
            else:
                p_value = "N/A"

            summary_rows.append(
                {
                    "Variant": variant_name,
                    "BestParams": format_params(
                        get_effective_logged_params(
                            variant_name,
                            resolve_frozen_params(frozen_configs, dataset_name, variant_name),
                        )
                    ),
                    "RMSE": f"{mean_rmse:.4f} +/- {std_rmse:.4f}",
                    "R2": f"{mean_r2:.4f} +/- {std_r2:.4f}",
                    "MAE": f"{mean_mae:.4f} +/- {std_mae:.4f}",
                    "Time": f"{mean_time:.2f}s",
                    "P-Value": p_value,
                    "_sort_key": mean_rmse,
                }
            )

            all_rows.append(
                {
                    "Dataset": dataset_name,
                    "Variant": variant_name,
                    "Protocol": DEFAULT_PROTOCOL_NAME,
                    "ConfigSource": "fixed_default" if not config_json_candidate else "external_frozen",
                    "BestParams": format_params(
                        get_effective_logged_params(
                            variant_name,
                            resolve_frozen_params(frozen_configs, dataset_name, variant_name),
                        )
                    ),
                    "RMSE_mean": mean_rmse,
                    "RMSE_std": std_rmse,
                    "R2_mean": mean_r2,
                    "R2_std": std_r2,
                    "MAE_mean": mean_mae,
                    "MAE_std": std_mae,
                    "Time_mean": mean_time,
                    "Time_std": std_time,
                    "AdjustedPValue": p_value,
                }
            )

        if summary_rows:
            df_summary = pd.DataFrame(summary_rows).sort_values(by="_sort_key").drop(columns=["_sort_key"])
            print(df_summary.to_string(index=False))
        if all_rows:
            pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Variant"]).to_csv(csv_path, index=False)
        print("-" * 100)

    if all_rows:
        df_results = pd.DataFrame(all_rows).sort_values(by=["Dataset", "RMSE_mean", "Variant"])
        df_results.to_csv(csv_path, index=False)
        print("\n" + "=" * 100)
        print("FINAL MECHANISM ABLATION RESULTS")
        print("=" * 100)
        print(df_results.to_string(index=False))
        print(f"\nResults CSV saved to: {csv_path}")

    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_mechanism_ablation()


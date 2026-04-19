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
    FAIRNESS_DATASETS,
    REHCO_FIXED_INTERACTION_PARAMS,
    Logger,
    PRACTICAL_BASELINE_METHODS,
    TEST_SIZE,
    evaluate_preprocessed_model,
    format_params,
    get_effective_logged_params,
    get_data_splits,
    load_data,
    load_frozen_configs,
    prepare_processed_payload,
    print_repro_info,
    resolve_frozen_params,
    timestamp_now,
)


DEFAULT_LABEL_RATIOS = [0.05, 0.10, 0.20]


def parse_args():
    parser = argparse.ArgumentParser(description="Run label-ratio study with practical baselines.")
    parser.add_argument("--datasets", nargs="*", default=FAIRNESS_DATASETS)
    parser.add_argument("--methods", nargs="*", default=PRACTICAL_BASELINE_METHODS)
    parser.add_argument("--label-ratios", nargs="*", type=float, default=DEFAULT_LABEL_RATIOS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "label_ratio"))
    parser.add_argument("--config-json", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run_label_ratio_study():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"label_ratio_study_log_{timestamp}{suffix}.log")
    csv_path = os.path.join(args.log_dir, f"label_ratio_study_results_{timestamp}{suffix}.csv")
    sys.stdout = Logger(log_path)
    config_json_candidate = args.config_json
    frozen_configs = load_frozen_configs(config_json_candidate) if config_json_candidate else {}

    print(f"Label Ratio Study Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Data Directory: {DATA_DIR}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Methods: {args.methods}")
    print(f"  - Label Ratios: {args.label_ratios}")
    print(f"  - Seeds: {args.seeds}")
    print(f"  - Test Size: {TEST_SIZE}")
    print(f"  - Protocol: {DEFAULT_PROTOCOL_NAME}")
    print("  - Validation Split: none")
    print("  - ReHCo Interaction Params: fixed")
    print(f"    - unlabeled_weight_ratio: {REHCO_FIXED_INTERACTION_PARAMS['unlabeled_weight_ratio']}")
    print(f"    - adversarial_weight: {REHCO_FIXED_INTERACTION_PARAMS['adversarial_weight']}")
    print(f"  - Frozen Config JSON: {config_json_candidate if config_json_candidate else '(none)'}")
    print("=" * 100)

    all_rows = []

    for dataset_name in args.datasets:
        X, y = load_data(os.path.join(DATA_DIR, dataset_name))

        for label_ratio in args.label_ratios:
            print(f"\nProcessing Dataset: {dataset_name} | labeled_ratio={label_ratio:.2f}")
            print("-" * 100)
            dataset_metrics = defaultdict(list)

            for seed in args.seeds:
                sys.stdout.terminal.write(".")
                sys.stdout.terminal.flush()

                X_train_labeled, y_train_labeled, X_unlabeled, X_test, y_test = get_data_splits(
                    X,
                    y,
                    test_size=TEST_SIZE,
                    labeled_ratio=label_ratio,
                    random_state=seed,
                )
                payload = prepare_processed_payload(
                    X_labeled=X_train_labeled,
                    y_labeled=y_train_labeled,
                    X_unlabeled=X_unlabeled,
                    X_eval=X_test,
                    y_eval=y_test,
                )

                for method_name in args.methods:
                    params = resolve_frozen_params(frozen_configs, dataset_name, method_name)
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

            print("\n" + "-" * 50)
            print(f"Summary for {dataset_name} @ labeled_ratio={label_ratio:.2f}:")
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

                summary_rows.append(
                    {
                        "Method": method_name,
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
                        "LabelRatio": label_ratio,
                        "Method": method_name,
                        "Protocol": DEFAULT_PROTOCOL_NAME,
                        "ConfigSource": "fixed_default" if not config_json_candidate else "external_frozen",
                        "BestParams": format_params(
                            get_effective_logged_params(
                                method_name,
                                resolve_frozen_params(frozen_configs, dataset_name, method_name),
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
                    }
                )

            if summary_rows:
                df_summary = pd.DataFrame(summary_rows).sort_values(by="_sort_key").drop(columns=["_sort_key"])
                print(df_summary.to_string(index=False))

            if all_rows:
                pd.DataFrame(all_rows).sort_values(by=["Dataset", "LabelRatio", "RMSE_mean", "Method"]).to_csv(
                    csv_path,
                    index=False,
                )
            print("-" * 50)

    if all_rows:
        df_results = pd.DataFrame(all_rows).sort_values(by=["Dataset", "LabelRatio", "RMSE_mean", "Method"])
        print("\n" + "=" * 100)
        print("FINAL LABEL RATIO STUDY RESULTS")
        print("=" * 100)
        print(df_results.to_string(index=False))
        print(f"\nResults CSV saved to: {csv_path}")

    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_label_ratio_study()


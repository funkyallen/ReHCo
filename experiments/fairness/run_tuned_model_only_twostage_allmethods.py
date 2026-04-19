from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

from experiments.shared.rewrite_experiment_utils import (
    BENCHMARK_METHODS,
    DATA_DIR,
    DEFAULT_SEEDS,
    REHCO_FIXED_INTERACTION_PARAMS,
    LABELED_RATIO,
    Logger,
    TEST_SIZE,
    TUNED_MODEL_GRIDS,
    TUNED_PROTOCOL_NAME,
    TUNING_SCREEN_SEEDS,
    TUNING_SEEDS,
    TWO_STAGE_TOP_K,
    VALIDATION_RATIO,
    format_params,
    get_effective_logged_params,
    print_repro_info,
    timestamp_now,
    tune_method,
)


def default_benchmark_datasets():
    return sorted([name for name in os.listdir(DATA_DIR) if name.lower().endswith(".csv")])


def parse_args():
    parser = argparse.ArgumentParser(description="Two-stage tuned benchmark across all methods.")
    parser.add_argument("--datasets", nargs="*", default=default_benchmark_datasets())
    parser.add_argument("--methods", nargs="*", default=BENCHMARK_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "fair_tuned"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run():
    args = parse_args()
    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    tuning_log_path = os.path.join(args.log_dir, f"tuned_driver_log_{timestamp}{suffix}.log")
    progress_csv_path = os.path.join(args.log_dir, "tuned_model_only_search_progress.csv")
    frozen_json_path = os.path.join(args.log_dir, "tuned_model_only_frozen_configs.json")
    benchmark_stdout_path = os.path.join(args.log_dir, "benchmark_stdout.txt")
    benchmark_stderr_path = os.path.join(args.log_dir, "benchmark_stderr.txt")

    sys.stdout = Logger(tuning_log_path)

    print(f"Two-Stage Tuned Benchmark Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Data Directory: {DATA_DIR}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Methods: {args.methods}")
    print(f"  - Benchmark Seeds: {args.seeds}")
    print(f"  - Test Size: {TEST_SIZE}")
    print(f"  - Labeled Ratio: {LABELED_RATIO}")
    print(f"  - Protocol: {TUNED_PROTOCOL_NAME}")
    print(f"  - Validation Ratio (within labeled pool): {VALIDATION_RATIO:.2f}")
    print("  - Two-Stage Tuning:")
    print(f"    - Screen Seeds: {TUNING_SCREEN_SEEDS}")
    print(f"    - Refit Seeds: {TUNING_SEEDS}")
    print(f"    - Top-K Refit: {TWO_STAGE_TOP_K}")
    print("  - ReHCo Interaction Params: fixed")
    print(f"    - unlabeled_weight_ratio: {REHCO_FIXED_INTERACTION_PARAMS['unlabeled_weight_ratio']}")
    print(f"    - adversarial_weight: {REHCO_FIXED_INTERACTION_PARAMS['adversarial_weight']}")
    print("  - Search Spaces:")
    for method in args.methods:
        print(f"    - {method}: {TUNED_MODEL_GRIDS[method]}")
    print("=" * 100)

    selected_configs = {}
    progress_rows = []

    for dataset_name in args.datasets:
        print(f"\nTuning Dataset: {dataset_name}")
        print("-" * 100)
        selected_configs[dataset_name] = {}

        for method_name in args.methods:
            print(f"Method: {method_name}")
            best_row, tuning_rows = tune_method(
                dataset_name=dataset_name,
                method_name=method_name,
                grid=TUNED_MODEL_GRIDS[method_name],
                verbose=args.verbose,
            )

            selected_configs[dataset_name][method_name] = best_row["params"]
            for row in tuning_rows:
                progress_rows.append(
                    {
                        "dataset": row["dataset"],
                        "method": row["method"],
                        "stage": row.get("stage", ""),
                        "seed_count": row.get("seed_count", len(TUNING_SEEDS)),
                        "config_index": row["config_index"],
                        "params": format_params(row["params"]),
                        "mean_val_rmse": row["mean_val_rmse"],
                        "std_val_rmse": row["std_val_rmse"],
                        "mean_val_mae": row["mean_val_mae"],
                        "screen_val_rmse": row.get("screen_val_rmse"),
                        "screen_val_mae": row.get("screen_val_mae"),
                    }
                )

            pd.DataFrame(progress_rows).to_csv(progress_csv_path, index=False)
            with open(frozen_json_path, "w", encoding="utf-8") as f:
                json.dump(selected_configs, f, indent=2, ensure_ascii=False)

            logged_params = get_effective_logged_params(method_name, best_row["params"])
            print(
                "  Selected -> "
                f"params={format_params(logged_params)} | "
                f"val_RMSE={best_row['mean_val_rmse']:.6f} +/- {best_row['std_val_rmse']:.6f} | "
                f"val_MAE={best_row['mean_val_mae']:.6f}"
            )

    print("\n" + "=" * 100)
    print("Tuning Complete")
    print("=" * 100)
    print(f"Frozen configs saved to: {frozen_json_path}")
    print(f"Tuning progress saved to: {progress_csv_path}")

    benchmark_cmd = [
        sys.executable,
        str(ROOT_DIR / "experiments" / "benchmark" / "run_full_benchmark.py"),
        "--log-dir",
        args.log_dir,
        "--tag",
        args.tag,
        "--config-json",
        frozen_json_path,
        "--datasets",
        *args.datasets,
        "--methods",
        *args.methods,
        "--seeds",
        *[str(seed) for seed in args.seeds],
    ]
    if args.verbose:
        benchmark_cmd.append("--verbose")

    print("Launching full benchmark with frozen configs...")
    print("Command:")
    print("  " + " ".join(benchmark_cmd))

    with open(benchmark_stdout_path, "w", encoding="utf-8") as stdout_f:
        with open(benchmark_stderr_path, "w", encoding="utf-8") as stderr_f:
            completed = subprocess.run(
                benchmark_cmd,
                stdout=stdout_f,
                stderr=stderr_f,
                check=False,
                cwd=ROOT_DIR,
            )

    print(f"Benchmark return code: {completed.returncode}")
    print(f"Benchmark stdout: {benchmark_stdout_path}")
    print(f"Benchmark stderr: {benchmark_stderr_path}")
    print(f"Global tuning log: {tuning_log_path}")

    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    run()


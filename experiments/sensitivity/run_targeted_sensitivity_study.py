from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from experiments.shared import rewrite_experiment_utils as reu
from core.rehco import ReHCo
from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    DEFAULT_PROTOCOL_NAME,
    DEFAULT_SEEDS,
    LABELED_RATIO,
    Logger,
    TEST_SIZE,
    build_rehco_params,
    get_data_splits,
    load_data,
    prepare_processed_payload,
    print_repro_info,
    timestamp_now,
)
from core.runtime_profile import release_cuda_cache_if_needed
from core.utils import set_seed


TARGET_DATASETS = [
    "Ames_Housing.csv",
    "Bank8FM.csv",
    "Pol.csv",
    "SGEMM_GPU.csv",
]

DEFAULT_SENSITIVITY_GRID = {
    "alpha_min": [0.00, 0.05, 0.10, 0.15, 0.20],
    "inc_trees": [5, 10, 15, 20, 30],
    "unlabeled_weight_ratio": [0.10, 0.30, 0.50, 0.70, 0.90],
}

DEFAULT_VALUES = {
    "alpha_min": 0.10,
    "inc_trees": 15,
    "unlabeled_weight_ratio": 0.5,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run targeted small-scale sensitivity study for the final ReHCo configuration.")
    parser.add_argument("--datasets", nargs="*", default=TARGET_DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--parameters",
        nargs="*",
        default=list(DEFAULT_SENSITIVITY_GRID.keys()),
        choices=list(DEFAULT_SENSITIVITY_GRID.keys()),
        help="Optional subset of parameter families to evaluate.",
    )
    parser.add_argument("--alpha-min-values", nargs="*", type=float, default=DEFAULT_SENSITIVITY_GRID["alpha_min"])
    parser.add_argument("--inc-trees-values", nargs="*", type=int, default=DEFAULT_SENSITIVITY_GRID["inc_trees"])
    parser.add_argument(
        "--unlabeled-weight-values",
        nargs="*",
        type=float,
        default=DEFAULT_SENSITIVITY_GRID["unlabeled_weight_ratio"],
    )
    parser.add_argument("--tag", default="targeted_sensitivity")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "sensitivity"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def build_sensitivity_grid(args):
    raw_grid = {
        "alpha_min": [float(v) for v in args.alpha_min_values],
        "inc_trees": [int(v) for v in args.inc_trees_values],
        "unlabeled_weight_ratio": [float(v) for v in args.unlabeled_weight_values],
    }
    grid = {}
    for param_name in args.parameters:
        default_value = DEFAULT_VALUES[param_name]
        values = raw_grid[param_name]
        if not any(math.isclose(float(v), float(default_value), abs_tol=1e-12) for v in values):
            raise ValueError(f"Default value {default_value} must be included in the grid for {param_name}.")
        grid[param_name] = sorted(values)
    return grid


@contextmanager
def patched_rehco_protocol(**overrides):
    old_protocol = dict(ReHCo.FIXED_PROTOCOL)
    try:
        ReHCo.FIXED_PROTOCOL.update(overrides)
        yield
    finally:
        ReHCo.FIXED_PROTOCOL = old_protocol


def evaluate_rehco(payload, seed, param_name, param_value, verbose=False):
    set_seed(seed)
    params = {}
    if param_name == "alpha_min":
        params["alpha_min"] = param_value
        protocol_overrides = {}
    elif param_name == "unlabeled_weight_ratio":
        params["unlabeled_weight_ratio"] = param_value
        protocol_overrides = {}
    elif param_name == "inc_trees":
        protocol_overrides = {"inc_trees": int(round(float(param_value)))}
    else:
        raise ValueError(f"Unsupported sensitivity parameter: {param_name}")

    X_lbl_proc = payload["X_labeled_proc"]
    X_unl_proc = payload["X_unlabeled_proc"]
    X_eval_proc = payload["X_eval_proc"]
    y_labeled = payload["y_labeled"]
    y_eval = payload["y_eval"]

    with patched_rehco_protocol(**protocol_overrides):
        model = ReHCo(
            random_state=seed,
            verbose=verbose,
            standardize_input=False,
            **build_rehco_params(seed, params),
        )
        start_time = time.time()
        model.fit(X_lbl_proc, y_labeled, X_unl_proc)
        elapsed = time.time() - start_time
        y_pred = model.predict(X_eval_proc)

    release_cuda_cache_if_needed()

    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_eval, y_pred))),
        "R2": float(r2_score(y_eval, y_pred)),
        "MAE": float(mean_absolute_error(y_eval, y_pred)),
        "Time": float(elapsed),
    }


def aggregate_runs(raw_df):
    grouped = (
        raw_df.groupby(["Dataset", "Parameter", "Value"], as_index=False)
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            Time_mean=("Time", "mean"),
            Time_std=("Time", "std"),
        )
        .sort_values(["Parameter", "Dataset", "RMSE_mean", "Value"])
    )
    return grouped


def summarize_against_default(summary_df):
    rows = []
    for param_name, default_value in DEFAULT_VALUES.items():
        param_df = summary_df[summary_df["Parameter"] == param_name].copy()
        default_df = param_df[np.isclose(param_df["Value"], default_value)].copy()
        default_map = dict(zip(default_df["Dataset"], default_df["RMSE_mean"]))

        for value in sorted(param_df["Value"].unique()):
            subset = param_df[np.isclose(param_df["Value"], value)].copy()
            ratios = []
            win = 0
            loss = 0
            tie = 0
            rank_values = []
            for dataset_name, group in param_df.groupby("Dataset"):
                ranked = group.sort_values("RMSE_mean").reset_index(drop=True)
                ranked["Rank"] = np.arange(1, len(ranked) + 1)
                rank_row = ranked[np.isclose(ranked["Value"], value)]
                if not rank_row.empty:
                    rank_values.append(float(rank_row.iloc[0]["Rank"]))

            for _, row in subset.iterrows():
                baseline = default_map[row["Dataset"]]
                ratio = row["RMSE_mean"] / baseline
                ratios.append(ratio)
                if row["RMSE_mean"] < baseline - 1e-12:
                    win += 1
                elif row["RMSE_mean"] > baseline + 1e-12:
                    loss += 1
                else:
                    tie += 1

            rows.append(
                {
                    "Parameter": param_name,
                    "Value": value,
                    "DefaultValue": default_value,
                    "GeoMeanRMSE_vs_Default": float(math.exp(np.mean(np.log(ratios)))) if ratios else np.nan,
                    "MeanRMSE_vs_Default": float(np.mean(ratios)) if ratios else np.nan,
                    "WinCount_vs_Default": win,
                    "LossCount_vs_Default": loss,
                    "TieCount_vs_Default": tie,
                    "AverageRankAcrossDatasets": float(np.mean(rank_values)) if rank_values else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values(["Parameter", "Value"])


def run_targeted_sensitivity():
    args = parse_args()
    sensitivity_grid = build_sensitivity_grid(args)

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"targeted_sensitivity_log_{timestamp}{suffix}.log")
    raw_csv_path = os.path.join(args.log_dir, f"targeted_sensitivity_raw_{timestamp}{suffix}.csv")
    summary_csv_path = os.path.join(args.log_dir, f"targeted_sensitivity_summary_{timestamp}{suffix}.csv")
    contrast_csv_path = os.path.join(args.log_dir, f"targeted_sensitivity_contrast_{timestamp}{suffix}.csv")
    report_path = os.path.join(args.log_dir, f"targeted_sensitivity_report_{timestamp}{suffix}.txt")
    sys.stdout = Logger(log_path)

    print(f"Targeted Sensitivity Study Start Time: {timestamp}")
    print("=" * 100)
    print_repro_info()
    print("=" * 100)
    print("Configuration:")
    print(f"  - Python Executable: {sys.executable}")
    print(f"  - Data Directory: {DATA_DIR}")
    print(f"  - Datasets: {args.datasets}")
    print(f"  - Seeds: {args.seeds}")
    print(f"  - Test Size: {TEST_SIZE}")
    print(f"  - Labeled Ratio: {LABELED_RATIO}")
    print(f"  - Protocol: {DEFAULT_PROTOCOL_NAME}")
    print(f"  - Parameter Grid: {sensitivity_grid}")
    print(f"  - Default Values: {DEFAULT_VALUES}")
    print("=" * 100)

    all_rows = []
    total_runs = len(args.datasets) * len(args.seeds) * sum(len(v) for v in sensitivity_grid.values())
    run_idx = 0

    for dataset_name in args.datasets:
        print(f"\nProcessing Dataset: {dataset_name}")
        print("-" * 100)
        X, y = load_data(os.path.join(DATA_DIR, dataset_name))

        payloads_by_seed = {}
        for seed in args.seeds:
            X_train_labeled, y_train_labeled, X_unlabeled, X_test, y_test = get_data_splits(
                X,
                y,
                test_size=TEST_SIZE,
                labeled_ratio=LABELED_RATIO,
                random_state=seed,
            )
            payloads_by_seed[seed] = prepare_processed_payload(
                X_labeled=X_train_labeled,
                y_labeled=y_train_labeled,
                X_unlabeled=X_unlabeled,
                X_eval=X_test,
                y_eval=y_test,
            )

        for param_name, values in sensitivity_grid.items():
            print(f"\n>> Parameter: {param_name} | values={values}")
            for value in values:
                for seed in args.seeds:
                    run_idx += 1
                    print(f"[{run_idx}/{total_runs}] {dataset_name} | {param_name}={value} | seed={seed}")
                    metrics = evaluate_rehco(
                        payload=payloads_by_seed[seed],
                        seed=seed,
                        param_name=param_name,
                        param_value=value,
                        verbose=args.verbose,
                    )
                    row = {
                        "Dataset": dataset_name,
                        "Parameter": param_name,
                        "Value": value,
                        "Seed": seed,
                        **metrics,
                    }
                    all_rows.append(row)
                    pd.DataFrame([row]).to_csv(
                        raw_csv_path,
                        mode="a",
                        header=not os.path.exists(raw_csv_path),
                        index=False,
                    )

    raw_df = pd.DataFrame(all_rows).sort_values(["Dataset", "Parameter", "Value", "Seed"])
    raw_df.to_csv(raw_csv_path, index=False)

    summary_df = aggregate_runs(raw_df)
    summary_df.to_csv(summary_csv_path, index=False)

    contrast_df = summarize_against_default(summary_df)
    contrast_df.to_csv(contrast_csv_path, index=False)

    lines = []
    lines.append("Targeted ReHCo Sensitivity Study")
    lines.append("=" * 80)
    lines.append(f"Raw CSV: {raw_csv_path}")
    lines.append(f"Summary CSV: {summary_csv_path}")
    lines.append(f"Contrast CSV: {contrast_csv_path}")
    lines.append("")
    for param_name in sensitivity_grid:
        lines.append(f"[{param_name}]")
        subset = contrast_df[contrast_df["Parameter"] == param_name]
        for row in subset.to_dict("records"):
            lines.append(
                f"  value={row['Value']}: geo_ratio_vs_default={row['GeoMeanRMSE_vs_Default']:.4f}, "
                f"avg_rank={row['AverageRankAcrossDatasets']:.2f}, "
                f"wins/losses/ties={int(row['WinCount_vs_Default'])}/{int(row['LossCount_vs_Default'])}/{int(row['TieCount_vs_Default'])}"
            )
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "=" * 100)
    print("FINAL TARGETED SENSITIVITY SUMMARY")
    print("=" * 100)
    print(summary_df.to_string(index=False))
    print("\n" + "-" * 100)
    print("DEFAULT-CONTRAST SUMMARY")
    print("-" * 100)
    print(contrast_df.to_string(index=False))
    print(f"\nRaw CSV saved to: {raw_csv_path}")
    print(f"Summary CSV saved to: {summary_csv_path}")
    print(f"Contrast CSV saved to: {contrast_csv_path}")
    print(f"Report saved to: {report_path}")
    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_targeted_sensitivity()


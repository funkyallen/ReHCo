from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import io
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from experiments.shared.rewrite_experiment_utils import (
    DATA_DIR,
    DEFAULT_PROTOCOL_NAME,
    DEFAULT_SEEDS,
    LABELED_RATIO,
    Logger,
    TEST_SIZE,
    build_method,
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
from core.runtime_profile import release_cuda_cache_if_needed
from core.utils import set_seed


EFFICIENCY_METHODS = [
    "ReHCo",
    "FT-Transformer",
    "XGBoost",
    "NN Self-Training",
]


def default_benchmark_datasets():
    return sorted([name for name in os.listdir(DATA_DIR) if name.lower().endswith(".csv")])


def parse_args():
    parser = argparse.ArgumentParser(description="Run efficiency / cost study on selected methods.")
    parser.add_argument("--datasets", nargs="*", default=default_benchmark_datasets())
    parser.add_argument("--methods", nargs="*", default=EFFICIENCY_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tag", default="efficiency_cost")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "results" / "generated" / "efficiency"))
    parser.add_argument("--config-json", default="")
    parser.add_argument("--predict-repeats", type=int, default=10)
    parser.add_argument("--predict-warmup", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def cuda_synchronize_if_needed():
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def _query_gpu_memory_with_pynvml(pid):
    try:
        import pynvml
    except Exception:
        return None

    try:
        pynvml.nvmlInit()
        total_mb = 0.0
        for idx in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            try:
                processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            except Exception:
                processes = []
            for proc in processes:
                if proc.pid == pid:
                    used_bytes = getattr(proc, "usedGpuMemory", 0)
                    if used_bytes and used_bytes > 0:
                        total_mb += used_bytes / (1024 ** 2)
        return total_mb
    except Exception:
        return None


def _query_gpu_memory_with_nvidia_smi(pid):
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        total_mb = 0.0
        for line in result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                proc_pid = int(parts[0])
                used_mb = float(parts[1])
            except ValueError:
                continue
            if proc_pid == pid:
                total_mb += used_mb
        return total_mb
    except Exception:
        return None


def current_process_gpu_memory_mb(pid=None):
    pid = pid or os.getpid()
    value = _query_gpu_memory_with_pynvml(pid)
    if value is not None:
        return value
    value = _query_gpu_memory_with_nvidia_smi(pid)
    if value is not None:
        return value
    return 0.0


class GpuMemoryMonitor(threading.Thread):
    def __init__(self, pid=None, poll_interval=0.1):
        super().__init__(daemon=True)
        self.pid = pid or os.getpid()
        self.poll_interval = poll_interval
        self.max_mb = 0.0
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                self.max_mb = max(self.max_mb, current_process_gpu_memory_mb(self.pid))
            except Exception:
                pass
            self._stop_event.wait(self.poll_interval)

    def stop(self):
        self._stop_event.set()


def count_torch_params(module):
    if module is None:
        return 0
    return int(sum(param.numel() for param in module.parameters() if param.requires_grad))


def count_xgb_tree_nodes(xgb_model):
    if xgb_model is None:
        return 0
    try:
        booster = xgb_model.get_booster()
        return int(len(booster.trees_to_dataframe()))
    except Exception:
        try:
            return int(xgb_model.get_booster().num_boosted_rounds())
        except Exception:
            return 0


def estimate_model_complexity(model_name, model):
    nn_params = 0
    tree_nodes = 0

    if model_name == "ReHCo":
        nn_params = count_torch_params(getattr(model, "nn_model", None))
        tree_nodes = count_xgb_tree_nodes(getattr(model, "xgb_model", None))
        params_type = "nn_trainable_params_plus_tree_nodes"
    elif model_name == "FT-Transformer":
        nn_params = count_torch_params(getattr(model, "model", None))
        params_type = "nn_trainable_params"
    elif model_name == "NN Self-Training":
        nn_params = count_torch_params(getattr(model, "model", None))
        params_type = "nn_trainable_params"
    elif model_name == "XGBoost":
        tree_nodes = count_xgb_tree_nodes(model)
        params_type = "tree_nodes"
    else:
        params_type = "unknown"

    return {
        "ParamType": params_type,
        "NNParamCount": int(nn_params),
        "TreeNodeCount": int(tree_nodes),
        "ApproxParamCount": int(nn_params + tree_nodes),
    }


def serialized_size_mb_of_torch_module(module):
    if module is None:
        return 0.0
    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    return len(buffer.getvalue()) / (1024 ** 2)


def serialized_size_mb_of_xgb_model(xgb_model):
    if xgb_model is None:
        return 0.0
    try:
        raw = xgb_model.get_booster().save_raw()
        return len(raw) / (1024 ** 2)
    except Exception:
        return 0.0


def estimate_model_size_mb(model_name, model):
    if model_name == "ReHCo":
        return serialized_size_mb_of_torch_module(getattr(model, "nn_model", None)) + serialized_size_mb_of_xgb_model(
            getattr(model, "xgb_model", None)
        )
    if model_name in {"FT-Transformer", "NN Self-Training"}:
        return serialized_size_mb_of_torch_module(getattr(model, "model", None))
    if model_name == "XGBoost":
        return serialized_size_mb_of_xgb_model(model)
    return 0.0


def fit_model_and_measure(model_name, model, mode, use_scaled_y, payload):
    X_lbl_proc = payload["X_labeled_proc"]
    X_unl_proc = payload["X_unlabeled_proc"]
    X_eval_proc = payload["X_eval_proc"]
    y_labeled = payload["y_labeled"]

    scaler_y = None
    if use_scaled_y:
        from sklearn.preprocessing import StandardScaler

        scaler_y = StandardScaler()
        y_train = scaler_y.fit_transform(y_labeled.reshape(-1, 1)).flatten()
    else:
        y_train = y_labeled

    release_cuda_cache_if_needed()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    baseline_gpu_mb = current_process_gpu_memory_mb()
    train_monitor = GpuMemoryMonitor()
    train_monitor.start()
    train_start = time.perf_counter()
    if mode == "supervised":
        model.fit(X_lbl_proc, y_train)
    else:
        model.fit(X_lbl_proc, y_train, X_unl_proc)
    cuda_synchronize_if_needed()
    train_elapsed = time.perf_counter() - train_start
    train_monitor.stop()
    train_monitor.join(timeout=1.0)
    train_peak_gpu_mb = max(0.0, train_monitor.max_mb - baseline_gpu_mb)

    complexity = estimate_model_complexity(model_name, model)
    model_size_mb = estimate_model_size_mb(model_name, model)

    return {
        "model": model,
        "scaler_y": scaler_y,
        "X_eval_proc": X_eval_proc,
        "TrainTimeSec": train_elapsed,
        "TrainPeakGpuMemMB": train_peak_gpu_mb,
        "ModelSizeMB": model_size_mb,
        **complexity,
    }


def predict_once(model, X_eval_proc, scaler_y=None):
    y_pred_raw = model.predict(X_eval_proc)
    if scaler_y is None:
        return np.asarray(y_pred_raw)
    return scaler_y.inverse_transform(np.asarray(y_pred_raw).reshape(-1, 1)).flatten()


def measure_inference(model, X_eval_proc, scaler_y=None, warmup=3, repeats=10):
    for _ in range(max(0, warmup)):
        _ = predict_once(model, X_eval_proc, scaler_y=scaler_y)
    cuda_synchronize_if_needed()

    release_cuda_cache_if_needed()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    baseline_gpu_mb = current_process_gpu_memory_mb()
    infer_monitor = GpuMemoryMonitor()
    infer_monitor.start()

    infer_start = time.perf_counter()
    final_pred = None
    for _ in range(max(1, repeats)):
        final_pred = predict_once(model, X_eval_proc, scaler_y=scaler_y)
    cuda_synchronize_if_needed()
    infer_elapsed = time.perf_counter() - infer_start
    infer_monitor.stop()
    infer_monitor.join(timeout=1.0)
    infer_peak_gpu_mb = max(0.0, infer_monitor.max_mb - baseline_gpu_mb)

    n_eval = max(1, len(X_eval_proc))
    avg_infer_sec = infer_elapsed / max(1, repeats)
    per_sample_us = (avg_infer_sec / n_eval) * 1e6

    return {
        "InferenceTimeSec": avg_infer_sec,
        "InferenceTimeMs": avg_infer_sec * 1e3,
        "InferenceUsPerSample": per_sample_us,
        "InferencePeakGpuMemMB": infer_peak_gpu_mb,
        "EvalSamples": n_eval,
        "PredShape": 0 if final_pred is None else int(len(final_pred)),
    }


def run_efficiency_cost_study():
    args = parse_args()

    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"efficiency_cost_log_{timestamp}{suffix}.log")
    raw_csv_path = os.path.join(args.log_dir, f"efficiency_cost_raw_{timestamp}{suffix}.csv")
    csv_path = os.path.join(args.log_dir, f"efficiency_cost_results_{timestamp}{suffix}.csv")
    summary_path = os.path.join(args.log_dir, f"efficiency_cost_summary_{timestamp}{suffix}.csv")
    sys.stdout = Logger(log_path)

    frozen_configs = load_frozen_configs(args.config_json) if args.config_json else {}

    print(f"Efficiency / Cost Study Start Time: {timestamp}")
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
    print(f"  - Frozen Config JSON: {args.config_json if args.config_json else '(none)'}")
    print(f"  - Inference Warmup: {args.predict_warmup}")
    print(f"  - Inference Repeats: {args.predict_repeats}")
    print("  - Note: training / inference times exclude preprocessing and data loading")
    print("=" * 100)

    all_rows = []

    for dataset_name in args.datasets:
        print(f"\nProcessing Dataset: {dataset_name}")
        print("-" * 100)
        X, y = load_data(os.path.join(DATA_DIR, dataset_name))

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

            for method_name in args.methods:
                set_seed(seed)
                params = resolve_frozen_params(frozen_configs, dataset_name, method_name)
                model, mode, use_scaled_y = build_method(
                    method_name,
                    seed,
                    payload["input_dim"],
                    params=params,
                    verbose=args.verbose,
                )
                try:
                    fit_stats = fit_model_and_measure(
                        model_name=method_name,
                        model=model,
                        mode=mode,
                        use_scaled_y=use_scaled_y,
                        payload=payload,
                    )
                    infer_stats = measure_inference(
                        model=fit_stats["model"],
                        X_eval_proc=fit_stats["X_eval_proc"],
                        scaler_y=fit_stats["scaler_y"],
                        warmup=args.predict_warmup,
                        repeats=args.predict_repeats,
                    )
                    all_rows.append(
                        {
                            "Dataset": dataset_name,
                            "Method": method_name,
                            "Seed": seed,
                            "Protocol": DEFAULT_PROTOCOL_NAME,
                            "ConfigSource": "external_frozen" if args.config_json else "fixed_default",
                            "BestParams": format_params(
                                get_effective_logged_params(
                                    method_name,
                                    resolve_frozen_params(frozen_configs, dataset_name, method_name),
                                )
                            ),
                            "TrainTimeSec": fit_stats["TrainTimeSec"],
                            "InferenceTimeSec": infer_stats["InferenceTimeSec"],
                            "InferenceTimeMs": infer_stats["InferenceTimeMs"],
                            "InferenceUsPerSample": infer_stats["InferenceUsPerSample"],
                            "TrainPeakGpuMemMB": fit_stats["TrainPeakGpuMemMB"],
                            "InferencePeakGpuMemMB": infer_stats["InferencePeakGpuMemMB"],
                            "PeakGpuMemMB": max(
                                fit_stats["TrainPeakGpuMemMB"],
                                infer_stats["InferencePeakGpuMemMB"],
                            ),
                            "ParamType": fit_stats["ParamType"],
                            "NNParamCount": fit_stats["NNParamCount"],
                            "TreeNodeCount": fit_stats["TreeNodeCount"],
                            "ApproxParamCount": fit_stats["ApproxParamCount"],
                            "ModelSizeMB": fit_stats["ModelSizeMB"],
                            "EvalSamples": infer_stats["EvalSamples"],
                        }
                    )
                except Exception as exc:
                    print(f"\n  [Seed {seed}] {method_name} failed on {dataset_name}: {exc}")
                finally:
                    release_cuda_cache_if_needed()

        if all_rows:
            pd.DataFrame(all_rows).sort_values(by=["Dataset", "Method", "Seed"]).to_csv(raw_csv_path, index=False)

        print("\n" + "-" * 50)
        print(f"Current finished rows: {len(all_rows)}")
        print("-" * 50)

    if not all_rows:
        print("No rows collected.")
        print(f"Global Log saved to: {log_path}")
        return

    df = pd.DataFrame(all_rows)
    dataset_summary = (
        df.groupby(["Dataset", "Method", "Protocol", "ConfigSource", "BestParams", "ParamType"], as_index=False)
        .agg(
            TrainTimeSec_mean=("TrainTimeSec", "mean"),
            TrainTimeSec_std=("TrainTimeSec", "std"),
            InferenceTimeMs_mean=("InferenceTimeMs", "mean"),
            InferenceTimeMs_std=("InferenceTimeMs", "std"),
            InferenceUsPerSample_mean=("InferenceUsPerSample", "mean"),
            InferenceUsPerSample_std=("InferenceUsPerSample", "std"),
            PeakGpuMemMB_mean=("PeakGpuMemMB", "mean"),
            PeakGpuMemMB_std=("PeakGpuMemMB", "std"),
            TrainPeakGpuMemMB_mean=("TrainPeakGpuMemMB", "mean"),
            InferencePeakGpuMemMB_mean=("InferencePeakGpuMemMB", "mean"),
            NNParamCount_mean=("NNParamCount", "mean"),
            TreeNodeCount_mean=("TreeNodeCount", "mean"),
            ApproxParamCount_mean=("ApproxParamCount", "mean"),
            ModelSizeMB_mean=("ModelSizeMB", "mean"),
            EvalSamples_mean=("EvalSamples", "mean"),
        )
        .sort_values(by=["Dataset", "Method"])
    )
    dataset_summary.to_csv(csv_path, index=False)

    method_summary = (
        dataset_summary.groupby(["Method", "ParamType"], as_index=False)
        .agg(
            TrainTimeSec_mean=("TrainTimeSec_mean", "mean"),
            InferenceTimeMs_mean=("InferenceTimeMs_mean", "mean"),
            InferenceUsPerSample_mean=("InferenceUsPerSample_mean", "mean"),
            PeakGpuMemMB_mean=("PeakGpuMemMB_mean", "mean"),
            NNParamCount_mean=("NNParamCount_mean", "mean"),
            TreeNodeCount_mean=("TreeNodeCount_mean", "mean"),
            ApproxParamCount_mean=("ApproxParamCount_mean", "mean"),
            ModelSizeMB_mean=("ModelSizeMB_mean", "mean"),
        )
        .sort_values(by=["TrainTimeSec_mean", "InferenceUsPerSample_mean", "Method"])
    )
    method_summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 100)
    print("EFFICIENCY / COST SUMMARY (AVERAGED ACROSS DATASETS)")
    print("=" * 100)
    print(method_summary.to_string(index=False))
    print("\nDATASET-LEVEL RESULTS")
    print("=" * 100)
    print(dataset_summary.to_string(index=False))
    print(f"\nRaw seed-level CSV saved to: {raw_csv_path}")
    print(f"Dataset-level CSV saved to: {csv_path}")
    print(f"Method summary CSV saved to: {summary_path}")
    print(f"Global Log saved to: {log_path}")


if __name__ == "__main__":
    run_efficiency_cost_study()


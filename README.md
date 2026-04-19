# ReHCo

ReHCo is the cleaned release package for the paper:

**ReHCo: A Reliability-Aware Heterogeneous Framework for Semi-Supervised Tabular Regression under Label Scarcity**

This folder contains the core code, experiment drivers, benchmark data, frozen configs, and released result snapshots needed to reproduce the paper in a cleaner open-source form.

## Naming note

This release package has been fully aligned with the paper-facing name `ReHCo`.

- Main implementation file: `core/rehco.py`
- Main estimator class: `ReHCo`
- Compatibility import: `rehco.py`
- Paper-facing method name: `ReHCo`

## Folder layout

- `core/`: main model, preprocessing, utility helpers, and baseline implementations
- `experiments/`: experiment drivers grouped by study type
- `data/`: the 10 benchmark CSV files used in the paper
- `results/`: curated final result snapshots mapped to the paper
- `configs/`: reusable frozen configs for tuned experiments

## Experiment layout

- `experiments/benchmark/`: main benchmark runners
- `experiments/fairness/`: tuned-setting and config-search scripts
- `experiments/ablation/`: ablation and control studies
- `experiments/sensitivity/`: label-ratio and parameter sensitivity scripts
- `experiments/efficiency/`: runtime and cost analysis
- `experiments/significance/`: statistical significance analysis
- `experiments/pilots/`: pilot studies used during method refinement
- `experiments/analysis/`: helper scripts for plots and merged summaries
- `experiments/shared/`: shared evaluation and tuning utilities

## Main experiment drivers

- `experiments/benchmark/run_full_benchmark.py`
- `experiments/ablation/run_practical_baseline_study.py`
- `experiments/ablation/run_mechanism_ablation.py`
- `experiments/sensitivity/run_label_ratio_study.py`
- `experiments/fairness/run_tuned_model_only_twostage_allmethods.py`
- `experiments/efficiency/run_efficiency_cost_study.py`
- `experiments/significance/run_significance_analysis.py`
- `experiments/sensitivity/run_targeted_sensitivity_study.py`
- `experiments/sensitivity/merge_targeted_sensitivity_results.py`

## Additional experiment and utility scripts

- `experiments/benchmark/run_benchmark.py`: legacy all-method benchmark driver including older baselines such as TabPFN and NODE
- `experiments/benchmark/run_new_baselines.py`: standalone runner for additional deep/tabular baselines
- `experiments/ablation/run_ablation.py`: legacy broader ablation script
- `experiments/ablation/evaluate_confirmation_bias.py`: confirmation-bias tracking experiment and dynamics figure generator
- `experiments/fairness/run_fairness_study.py`: tuned-setting sanity-check runner with frozen-config support
- `experiments/fairness/run_rehco_config_search.py`: model-only config search utility for ReHCo
- `experiments/pilots/run_validation_guided_pilot.py`: pilot comparing validation-guided and heuristic gating variants
- `experiments/pilots/run_mutual_guidance_pilot.py`: pilot for fixed vs validation-guided mutual update
- `experiments/pilots/run_fusion_mode_pilot.py`: pilot for alternative final fusion modes
- `experiments/sensitivity/run_sensitivity.py`: legacy broader sensitivity-analysis script
- `experiments/analysis/merge_logs.py`: helper for merging split benchmark logs
- `experiments/analysis/get_high_precision_metrics.py`: high-precision RMSE/MAE summary exporter for selected datasets
- `experiments/analysis/plot_radar_chart.py`: legacy radar-chart plotter for benchmark snapshots
- `experiments/analysis/run_plot.py`: legacy normalized performance bar-chart plotter

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default full benchmark:

```bash
python experiments/benchmark/run_full_benchmark.py --log-dir results/generated/default_protocol
```

Run the practical baseline control:

```bash
python experiments/ablation/run_practical_baseline_study.py --log-dir results/generated/practical_baseline
```

Run the mechanism ablation:

```bash
python experiments/ablation/run_mechanism_ablation.py --log-dir results/generated/mechanism_ablation
```

Run the label-ratio study with the paper defaults:

```bash
python experiments/sensitivity/run_label_ratio_study.py --log-dir results/generated/label_ratio
```

Run the tuned benchmark:

```bash
python experiments/fairness/run_tuned_model_only_twostage_allmethods.py --log-dir results/generated/fair_tuned
```

Run the efficiency study using the frozen tuned configs:

```bash
python experiments/efficiency/run_efficiency_cost_study.py --config-json configs/tuned_model_only_frozen_configs.json --log-dir results/generated/efficiency
```

Run significance analysis on the released default benchmark CSV:

```bash
python experiments/significance/run_significance_analysis.py --input results/default_protocol/full_benchmark_results.csv --output-dir results/generated/significance
```

Run the targeted sensitivity study:

```bash
python experiments/sensitivity/run_targeted_sensitivity_study.py --log-dir results/generated/sensitivity
```



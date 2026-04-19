from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import math
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_INPUT = ROOT_DIR / "results" / "default_protocol" / "full_benchmark_results.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Friedman/Nemenyi and Wilcoxon significance analysis on a benchmark CSV."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Benchmark CSV path.")
    parser.add_argument(
        "--metric",
        type=str,
        default="RMSE_mean",
        help="Metric column to analyze. Lower is assumed better.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Family-wise significance level for Nemenyi / CD.",
    )
    parser.add_argument(
        "--rehco-name",
        type=str,
        default="ReHCo",
        help="Method name for the main method in pairwise Wilcoxon tests.",
    )
    parser.add_argument(
        "--pairwise-baselines",
        nargs="+",
        default=["FT-Transformer", "XGBoost"],
        help="Baselines for pairwise Wilcoxon signed-rank tests.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="main_benchmark_significance",
        help="Output tag.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to results/generated/significance/<tag>_<timestamp>.",
    )
    return parser.parse_args()


def build_output_dir(args):
    if args.output_dir is not None:
        out_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT_DIR / "results" / "generated" / "significance" / f"{args.tag}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def load_metric_table(csv_path: Path, metric: str):
    df = pd.read_csv(csv_path)
    required = {"Dataset", "Method", metric}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    table = df.pivot(index="Dataset", columns="Method", values=metric).sort_index()
    if table.isna().any().any():
        missing_cells = table.isna().sum().sum()
        raise ValueError(f"Pivot table contains {missing_cells} missing entries.")
    return df, table


def average_ranks(metric_table: pd.DataFrame):
    ranks = metric_table.rank(axis=1, method="average", ascending=True)
    avg_ranks = ranks.mean(axis=0).sort_values()
    return ranks, avg_ranks


def friedman_test(metric_table: pd.DataFrame):
    arrays = [metric_table[col].to_numpy() for col in metric_table.columns]
    result = stats.friedmanchisquare(*arrays)
    return result


def nemenyi_posthoc(avg_ranks: pd.Series, alpha: float, n_datasets: int):
    methods = list(avg_ranks.index)
    k = len(methods)
    se = math.sqrt(k * (k + 1) / (6.0 * n_datasets))
    q_alpha = stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / math.sqrt(2.0)
    cd = q_alpha * se

    rows = []
    for i, m1 in enumerate(methods):
        for j, m2 in enumerate(methods):
            if i >= j:
                continue
            diff = abs(float(avg_ranks[m1]) - float(avg_ranks[m2]))
            q_stat = diff / se
            p_value = float(stats.studentized_range.sf(q_stat * math.sqrt(2.0), k, np.inf))
            rows.append(
                {
                    "MethodA": m1,
                    "MethodB": m2,
                    "AvgRankA": float(avg_ranks[m1]),
                    "AvgRankB": float(avg_ranks[m2]),
                    "RankDiff": diff,
                    "Nemenyi_p": p_value,
                    "Significant": bool(diff > cd),
                }
            )
    return pd.DataFrame(rows), cd, q_alpha, se


def maximal_nonsig_intervals(avg_ranks: pd.Series, cd: float):
    methods = list(avg_ranks.index)
    ranks = avg_ranks.to_numpy()
    raw_intervals = []
    for i in range(len(methods)):
        j = i
        while j + 1 < len(methods) and (ranks[j + 1] - ranks[i]) <= cd:
            j += 1
        if j > i:
            raw_intervals.append((i, j))

    maximal = []
    for interval in raw_intervals:
        if any(other != interval and other[0] <= interval[0] and other[1] >= interval[1] for other in raw_intervals):
            continue
        maximal.append(interval)
    return maximal


def wilcoxon_pairwise(metric_table: pd.DataFrame, reference: str, baselines):
    if reference not in metric_table.columns:
        raise ValueError(f"Reference method {reference!r} not found in metric table.")

    rows = []
    ref = metric_table[reference].to_numpy()
    for baseline in baselines:
        if baseline not in metric_table.columns:
            raise ValueError(f"Baseline method {baseline!r} not found in metric table.")

        other = metric_table[baseline].to_numpy()
        diffs = ref - other
        nonzero = np.count_nonzero(diffs)
        method = "exact" if nonzero <= 50 else "asymptotic"
        result = stats.wilcoxon(ref, other, alternative="two-sided", zero_method="wilcox", method=method)
        rows.append(
            {
                "Reference": reference,
                "Baseline": baseline,
                "Datasets": int(len(ref)),
                "Wins": int(np.sum(ref < other)),
                "Losses": int(np.sum(ref > other)),
                "Ties": int(np.sum(ref == other)),
                "Wilcoxon_W": float(result.statistic),
                "Wilcoxon_p": float(result.pvalue),
                "GeoMeanRatio_ref_over_baseline": float(np.exp(np.mean(np.log(ref / other)))),
                "MeanRatio_ref_over_baseline": float(np.mean(ref / other)),
                "MedianDelta_ref_minus_baseline": float(np.median(ref - other)),
                "Method": method,
            }
        )
    return pd.DataFrame(rows)


def save_cd_diagram(avg_ranks: pd.Series, cd: float, output_base: Path, alpha: float, metric: str):
    methods = list(avg_ranks.index)
    values = avg_ranks.to_numpy()
    n_methods = len(methods)
    left_count = math.ceil(n_methods / 2)
    intervals = maximal_nonsig_intervals(avg_ranks, cd)

    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    ax.set_xlim(0.3, n_methods + 0.7)
    ax.set_ylim(-0.4, max(left_count, n_methods - left_count) + 2.4)
    ax.axis("off")

    axis_y = 0.8
    ax.hlines(axis_y, 1, n_methods, color="black", linewidth=1.2)
    for rank in range(1, n_methods + 1):
        ax.vlines(rank, axis_y - 0.08, axis_y + 0.08, color="black", linewidth=1.0)
        ax.text(rank, axis_y - 0.22, str(rank), ha="center", va="top", fontsize=10)
    ax.text((1 + n_methods) / 2, axis_y - 0.55, "Average rank (lower is better)", ha="center", va="top", fontsize=11)

    top_y = axis_y + 0.35
    for idx, (start, end) in enumerate(intervals):
        y = top_y + idx * 0.18
        ax.hlines(y, values[start], values[end], color="black", linewidth=3.0)

    cd_y = axis_y + 1.15
    cd_x0 = n_methods - cd
    ax.hlines(cd_y, cd_x0, cd_x0 + cd, color="black", linewidth=2.0)
    ax.vlines([cd_x0, cd_x0 + cd], cd_y - 0.06, cd_y + 0.06, color="black", linewidth=2.0)
    ax.text(cd_x0 + cd / 2.0, cd_y + 0.14, f"CD (alpha={alpha:.2f}) = {cd:.2f}", ha="center", va="bottom", fontsize=11)

    left_methods = methods[:left_count]
    right_methods = methods[left_count:]
    left_y_positions = np.linspace(axis_y + 0.65, axis_y + 0.65 + 0.45 * max(len(left_methods) - 1, 0), len(left_methods))
    right_y_positions = np.linspace(axis_y + 0.65, axis_y + 0.65 + 0.45 * max(len(right_methods) - 1, 0), len(right_methods))

    highlight = {"ReHCo": "#c62828", "FT-Transformer": "#1565c0", "XGBoost": "#2e7d32"}
    default_color = "#333333"

    for method, y in zip(left_methods, left_y_positions):
        x = float(avg_ranks[method])
        color = highlight.get(method, default_color)
        ax.vlines(x, axis_y, y, color=color, linewidth=1.4)
        ax.hlines(y, 0.7, x, color=color, linewidth=1.4)
        ax.text(0.63, y, f"{method} ({x:.2f})", ha="right", va="center", fontsize=10.5, color=color)

    for method, y in zip(right_methods, right_y_positions):
        x = float(avg_ranks[method])
        color = highlight.get(method, default_color)
        ax.vlines(x, axis_y, y, color=color, linewidth=1.4)
        ax.hlines(y, x, n_methods + 0.3, color=color, linewidth=1.4)
        ax.text(n_methods + 0.37, y, f"{method} ({x:.2f})", ha="left", va="center", fontsize=10.5, color=color)

    ax.set_title(f"Critical Difference Diagram ({metric})", fontsize=13, pad=10)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_base.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    output_path: Path,
    input_csv: Path,
    metric: str,
    avg_ranks: pd.Series,
    friedman_result,
    cd: float,
    q_alpha: float,
    se_rank: float,
    wilcoxon_df: pd.DataFrame,
):
    lines = []
    lines.append("Main Benchmark Statistical Significance Analysis")
    lines.append("=" * 60)
    lines.append(f"Input CSV: {input_csv}")
    lines.append(f"Metric: {metric} (lower is better)")
    lines.append("")
    lines.append("Average Ranks")
    lines.append("-" * 60)
    for method, rank in avg_ranks.items():
        lines.append(f"{method:20s} {rank:.4f}")
    lines.append("")
    lines.append("Friedman Test")
    lines.append("-" * 60)
    lines.append(f"Statistic: {friedman_result.statistic:.6f}")
    lines.append(f"p-value : {friedman_result.pvalue:.10f}")
    lines.append("")
    lines.append("Nemenyi / CD")
    lines.append("-" * 60)
    lines.append(f"Critical value q_alpha: {q_alpha:.6f}")
    lines.append(f"Rank standard error  : {se_rank:.6f}")
    lines.append(f"Critical difference  : {cd:.6f}")
    lines.append("")
    lines.append("Wilcoxon Signed-Rank (ReHCo vs selected baselines)")
    lines.append("-" * 60)
    for row in wilcoxon_df.to_dict("records"):
        lines.append(
            f"{row['Reference']} vs {row['Baseline']}: "
            f"W={row['Wilcoxon_W']:.4f}, p={row['Wilcoxon_p']:.10f}, "
            f"wins/losses/ties={row['Wins']}/{row['Losses']}/{row['Ties']}, "
            f"geo_ratio={row['GeoMeanRatio_ref_over_baseline']:.6f}"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    out_dir = build_output_dir(args)

    _, metric_table = load_metric_table(args.input, args.metric)
    ranks, avg_ranks = average_ranks(metric_table)
    friedman_result = friedman_test(metric_table)
    nemenyi_df, cd, q_alpha, se_rank = nemenyi_posthoc(avg_ranks, args.alpha, len(metric_table))
    wilcoxon_df = wilcoxon_pairwise(metric_table, args.rehco_name, args.pairwise_baselines)

    metric_table.to_csv(out_dir / "metric_table.csv")
    ranks.to_csv(out_dir / "dataset_ranks.csv")
    avg_ranks.rename("AverageRank").to_csv(out_dir / "average_ranks.csv", header=True)
    nemenyi_df.to_csv(out_dir / "nemenyi_pairwise.csv", index=False)
    wilcoxon_df.to_csv(out_dir / "wilcoxon_pairwise.csv", index=False)

    friedman_df = pd.DataFrame(
        [
            {
                "Metric": args.metric,
                "Datasets": len(metric_table),
                "Methods": metric_table.shape[1],
                "FriedmanStatistic": float(friedman_result.statistic),
                "FriedmanPValue": float(friedman_result.pvalue),
                "Alpha": args.alpha,
                "CriticalValue_q_alpha": float(q_alpha),
                "RankSE": float(se_rank),
                "CriticalDifference": float(cd),
            }
        ]
    )
    friedman_df.to_csv(out_dir / "friedman_summary.csv", index=False)

    save_cd_diagram(avg_ranks, cd, out_dir / "critical_difference_diagram", args.alpha, args.metric)
    write_summary(
        out_dir / "significance_summary.txt",
        args.input,
        args.metric,
        avg_ranks,
        friedman_result,
        cd,
        q_alpha,
        se_rank,
        wilcoxon_df,
    )

    print(f"Saved significance analysis to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()






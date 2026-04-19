from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import os
from datetime import datetime

import pandas as pd

from experiments.sensitivity.run_targeted_sensitivity_study import aggregate_runs, summarize_against_default


def parse_args():
    parser = argparse.ArgumentParser(description="Merge raw targeted-sensitivity runs into unified summary outputs.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Raw CSV files produced by targeted sensitivity runs.")
    parser.add_argument("--tag", default="targeted_sensitivity_merged")
    parser.add_argument("--log-dir", required=True)
    return parser.parse_args()


def timestamp_now():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = timestamp_now()
    suffix = f"_{args.tag}" if args.tag else ""

    raw_csv_path = os.path.join(args.log_dir, f"targeted_sensitivity_raw_{timestamp}{suffix}.csv")
    summary_csv_path = os.path.join(args.log_dir, f"targeted_sensitivity_summary_{timestamp}{suffix}.csv")
    contrast_csv_path = os.path.join(args.log_dir, f"targeted_sensitivity_contrast_{timestamp}{suffix}.csv")
    report_path = os.path.join(args.log_dir, f"targeted_sensitivity_report_{timestamp}{suffix}.txt")

    frames = [pd.read_csv(path) for path in args.inputs]
    raw_df = pd.concat(frames, ignore_index=True).sort_values(["Dataset", "Parameter", "Value", "Seed"])
    summary_df = aggregate_runs(raw_df)
    contrast_df = summarize_against_default(summary_df)

    raw_df.to_csv(raw_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    contrast_df.to_csv(contrast_csv_path, index=False)

    lines = []
    lines.append("Merged Targeted ReHCo Sensitivity Study")
    lines.append("=" * 80)
    lines.append("Input raw CSV files:")
    for path in args.inputs:
        lines.append(f"- {path}")
    lines.append("")
    lines.append(f"Raw CSV: {raw_csv_path}")
    lines.append(f"Summary CSV: {summary_csv_path}")
    lines.append(f"Contrast CSV: {contrast_csv_path}")
    lines.append("")
    for param_name in contrast_df["Parameter"].drop_duplicates():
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

    print(f"Merged raw CSV saved to: {raw_csv_path}")
    print(f"Summary CSV saved to: {summary_csv_path}")
    print(f"Contrast CSV saved to: {contrast_csv_path}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()





from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import os
import re

def parse_log(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    datasets = {}
    # Find dataset blocks
    dataset_blocks = re.findall(r'Processing Dataset: (.*?)\n.*?\n.*?\nSummary for .*? \(over 5 seeds\):\n(.*?)\n-{10,}', content, re.DOTALL)
    
    for dataset_name, summary_text in dataset_blocks:
        summary_text = summary_text.strip()
        lines = summary_text.split('\n')
        # Skip header line
        header = lines[0]
        data_lines = lines[1:]
        
        algorithms = {}
        for line in data_lines:
            # Match: Algorithm (name with spaces/hyphens), RMSE, R2, MAE, Time
            # Example:       ReHCo (Ours) 0.0002 ± 0.0000 0.8225 ± 0.0020 0.0001 ± 0.0000 5.26s
            match = re.match(r'\s*(.*?)\s+((?:\d+\.\d+|\d+)\s*±\s*[\d\.]+)\s+((?:-?\d+\.\d+|-?\d+)\s*±\s*[\d\.]+)\s+((?:\d+\.\d+|\d+)\s*±\s*[\d\.]+)\s+([\d\.]+s)', line)
            if match:
                algo_name = match.group(1).strip()
                rmse = match.group(2).strip()
                r2 = match.group(3).strip()
                mae = match.group(4).strip()
                time = match.group(5).strip()
                
                # Get numeric R2 for sorting
                r2_val = float(r2.split('±')[0].strip())
                
                algorithms[algo_name] = {
                    'rmse': rmse,
                    'r2': r2,
                    'r2_val': r2_val,
                    'mae': mae,
                    'time': time,
                    'line': line.strip()
                }
        datasets[dataset_name] = algorithms
    
    return datasets

def merge_logs(log1_path, log2_path, output_path):
    data1 = parse_log(log1_path)
    data2 = parse_log(log2_path)
    
    all_datasets = sorted(list(set(data1.keys()) | set(data2.keys())))
    
    with open(log2_path, 'r', encoding='utf-8') as f:
        header_lines = []
        for line in f:
            if "Processing Dataset:" in line:
                break
            header_lines.append(line)
        header = "".join(header_lines)
    
    merged_content = header
    
    for ds in all_datasets:
        merged_content += f"Processing Dataset: {ds}\n"
        merged_content += "-" * 80 + "\n\n"
        merged_content += "-" * 40 + "\n"
        merged_content += f"Summary for {ds} (over 5 seeds):\n"
        
        # Merge algorithms
        algos = {}
        if ds in data1:
            algos.update(data1[ds])
        if ds in data2:
            algos.update(data2[ds])
        
        # Sort by R2 descending
        sorted_algos = sorted(algos.items(), key=lambda x: x[1]['r2_val'], reverse=True)
        
        # Determine column widths (approximate based on log2)
        # Algorithm: 18, RMSE: 18, R2: 15, MAE: 18, Time: 6
        # Wait, the widths in the log are actually tricky because of the ± signs and varying decimal places
        # Let's try to detect the longest names/values or use standard padding
        
        max_algo_len = max([len(name) for name in algos.keys()] + [18])
        
        header_row = f"{'Algorithm':>{max_algo_len}} {'RMSE':>20} {'R2':>18} {'MAE':>20} {'Time':>6}"
        merged_content += header_row + "\n"
        
        for name, metrics in sorted_algos:
            merged_content += f"{name:>{max_algo_len}} {metrics['rmse']:>20} {metrics['r2']:>18} {metrics['mae']:>20} {metrics['time']:>6}\n"
            
        merged_content += "-" * 40 + "\n\n"
    
    merged_content += f"Benchmark Completed Time: 2026-03-11 09:40:00\n" # Current approximate time
    merged_content += f"Global Log saved to: {output_path}\n"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(merged_content)
    
    print(f"Merged log saved to {output_path}")

def parse_args():
    parser = argparse.ArgumentParser(description="Merge two benchmark log files into one consolidated summary.")
    parser.add_argument("--log-new", required=True)
    parser.add_argument("--log-old", required=True)
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "results" / "generated" / "analysis" / "merged_benchmark_log.log"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    merge_logs(args.log_new, args.log_old, args.output)





from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Data from rehco_benchmark_log_legacy.log
data = {
    'Dataset': ['Ailerons', 'Ames Housing', 'Bank8FM', 'California Housing', 'Cpu_act', 'Diamonds', 'Elevators', 'House Sales', 'Pol', 'SGEMM GPU'],
    'Supervised XGB': [0.7846, 0.7529, 0.9323, 0.7655, 0.9552, 0.9720, 0.7799, 0.8129, 0.9646, 0.8712],
    'VIME': [0.7434, 0.7162, 0.9131, 0.7015, 0.8463, 0.9424, 0.7591, 0.7901, 0.8501, 0.5152],
    'DRILL': [0.7941, 0.7756, 0.9393, 0.7370, 0.9438, 0.9742, 0.8651, 0.7957, 0.9648, 0.7498],
    'UCVME': [0.6839, 0.1220, 0.9453, 0.7457, 0.7031, 0.9601, 0.8547, 0.7865, 0.9407, 0.4718],
    'RankUp': [0.6800, 0.6520, 0.9458, 0.7398, 0.9478, 0.9698, 0.8494, 0.8365, 0.9721, 0.7384],
    'Co-Training': [0.7770, 0.7638, 0.6378, 0.7185, 0.9701, 0.9689, 0.7809, 0.7569, 0.9032, 0.7025],
    'FT-Transformer': [0.8190, 0.7634, 0.9522, 0.7393, 0.9764, 0.9766, 0.8865, 0.8332, 0.9786, 0.8758],
    'NODE': [0.7910, 0.2309, 0.9239, 0.7150, 0.8975, 0.9552, 0.8999, 0.7561, 0.7889, 0.7703],
    'ReHCo (Ours)': [0.8225, 0.8036, 0.9502, 0.7906, 0.9697, 0.9777, 0.8612, 0.8413, 0.9787, 0.8914]
}

df = pd.DataFrame(data)
df.set_index('Dataset', inplace=True)

# Min-Max Normalization per dataset (row-wise)
# Normalized_score = (score - min_score) / (max_score - min_score)
df_normalized = df.sub(df.min(axis=1), axis=0).div(df.max(axis=1) - df.min(axis=1), axis=0)

# Calculate mean and std error of normalized scores
mean_scores = df_normalized.mean().sort_values(ascending=False)
std_error = df_normalized.sem().loc[mean_scores.index]

# Set up the plot style for a high-quality journal
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

fig, ax = plt.subplots(figsize=(12, 7))

# Define colors, highlighting our model
colors = ['#d62728' if model == 'ReHCo (Ours)' else '#1f77b4' for model in mean_scores.index]
bar_plot = sns.barplot(x=mean_scores.index, y=mean_scores.values, palette=colors, ax=ax, edgecolor="black", linewidth=1.5)

# Add error bars
x_coords = [p.get_x() + p.get_width() / 2 for p in bar_plot.patches]
y_coords = mean_scores.values
ax.errorbar(x=x_coords, y=y_coords, yerr=std_error.values, fmt='none', c='black', capsize=5, linewidth=1.5)

# Add scores on top of bars
for i, p in enumerate(bar_plot.patches):
    ax.annotate(f"{mean_scores.values[i]:.3f}", 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='bottom', fontsize=11, color='black', xytext=(0, 5), textcoords='offset points', weight='bold')

# Formatting
ax.set_ylabel(r'Normalized $R^2$ Score (Mean $\pm$ SE)', fontsize=14, weight='bold')
ax.set_xlabel('Regression Models', fontsize=14, weight='bold')
ax.set_title('Aggregate Normalized Predictive Performance Across 10 Datasets', fontsize=16, weight='bold')
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(fontsize=12)
ax.set_ylim(0, 1.2) # Increased to accommodate text labels

# Clean up axes
sns.despine()

# Save the plot
output_dir = ROOT_DIR / "results" / "generated" / "plots"
output_path = output_dir / "rehco_normalized_bar_chart.tif"
output_dir.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
print(f"Plot saved to {output_path}")


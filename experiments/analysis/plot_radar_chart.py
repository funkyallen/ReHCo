from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import pi
import os

# Data from Table 1
data = {
    'Dataset': ['Ailerons', 'Ames Housing', 'California Housing', 'Diamonds', 'Elevators', 'House Sales', 'Pol', 'SGEMM GPU', 'Bank8FM', 'Cpu_act'],
    'Supervised XGB': [0.7846, 0.7694, 0.7662, 0.9719, 0.7799, 0.8156, 0.9646, 0.8716, 0.9323, 0.9552],
    'VIME': [0.7537, 0.6986, 0.6433, 0.9537, 0.7746, 0.7905, 0.8550, 0.5365, 0.9131, 0.8463],
    'DRILL': [0.7954, 0.6822, 0.7314, 0.9740, 0.8638, 0.7827, 0.9694, 0.7425, 0.9393, 0.9438],
    'RankUp': [0.7204, 0.6259, 0.7223, 0.9683, 0.8336, 0.8383, 0.9718, 0.7457, 0.9458, 0.9478],
    'Co-Training': [0.7612, 0.7696, 0.7199, 0.9641, 0.8003, 0.8039, 0.9654, 0.8032, 0.6378, 0.9701],
    'ReHCo (Ours)': [0.8211, 0.8001, 0.7893, 0.9774, 0.8605, 0.8417, 0.9786, 0.8873, 0.9502, 0.9697]
}

df = pd.DataFrame(data)

# Normalize data for radar chart (Min-Max scaling per dataset to make differences visible)
df_norm = df.copy()
for i, row in df.iterrows():
    min_val = min(row[1:])
    max_val = max(row[1:])
    # Add a small buffer to min/max so lines don't hit the center or absolute edge perfectly all the time
    buffer = (max_val - min_val) * 0.1 if max_val != min_val else 0.01
    
    # Scale from 0.1 to 1.0 (to avoid overlapping at the absolute center)
    for col in df.columns[1:]:
        df_norm.at[i, col] = 0.1 + 0.9 * (row[col] - (min_val - buffer)) / ((max_val + buffer) - (min_val - buffer))

# Prepare variables
categories = list(df['Dataset'])
N = len(categories)

# We are going to plot the polygon for each algorithm
algorithms = ['Supervised XGB', 'DRILL', 'RankUp', 'ReHCo (Ours)'] # Simplify by dropping VIME and Co-Training to avoid clutter
colors = ['#1f77b4', '#2ca02c', '#9467bd', '#d62728'] # Blue, Green, Purple, Red

# What will be the angle of each axis in the plot? (we divide the plot / number of variable)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

# Initialise the spider plot
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

# If you want the first axis to be on top:
ax.set_theta_offset(pi / 2)
ax.set_theta_direction(-1)

# Draw one axe per variable + add labels
plt.xticks(angles[:-1], categories, size=11, fontweight='bold')

# Draw ylabels
ax.set_rlabel_position(0)
plt.yticks([], [], color="grey", size=7)
plt.ylim(0, 1.05)

# Plot data
for idx, algo in enumerate(algorithms):
    values = df_norm[algo].tolist()
    values += values[:1]
    
    linewidth = 3 if algo == 'ReHCo (Ours)' else 1.5
    linestyle = 'solid' if algo == 'ReHCo (Ours)' else 'dashed'
    alpha_fill = 0.25 if algo == 'ReHCo (Ours)' else 0.05
    zorder = 10 if algo == 'ReHCo (Ours)' else 1
    
    ax.plot(angles, values, linewidth=linewidth, linestyle=linestyle, color=colors[idx], label=algo, zorder=zorder)
    ax.fill(angles, values, color=colors[idx], alpha=alpha_fill, zorder=zorder)

# Add legend
plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=12, title="Models", title_fontsize='13')

plt.title("Relative R² Performance Topology Across Industrial Datasets", size=16, fontweight='bold', y=1.08)

# Save plot
output_dir = ROOT_DIR / "results" / "generated" / "plots"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "rehco_radar_chart.png"
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Radar chart saved to: {output_path}")


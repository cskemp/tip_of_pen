import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

save_folder = "figure"  # Change this to your desired folder path
file_name = "Sensitivity_Heatmap_H2_H64.png"

# ==========================================
# 1. PREPARE YOUR VERIFIED DATA
# ==========================================

data = {
    'Epoch': list(range(1, 21)),
    
    'H_64': [0.29, 0.26, 0.17, 0.21, 0.06, 0.11, 0.07, 0.02, 0.07, 0.17, 
             0.12, 0.05, 0.08, 0.13, 0.09, 0.03, 0.00, 0.12, 0.11, 0.04],

    'H_32': [0.27, 0.32, 0.32, 0.32, 0.30, 0.28, 0.25, 0.26, 0.22, 0.24,
             0.23, 0.25, 0.21, 0.26, 0.20, 0.20, 0.19, 0.25, 0.20, 0.20],
             
    'H_28': [0.25, 0.27, 0.28, 0.28, 0.28, 0.28, 0.26, 0.28, 0.28, 0.27,
             0.26, 0.23, 0.23, 0.29, 0.27, 0.26, 0.26, 0.26, 0.25, 0.23],

    'H_26': [0.22, 0.24, 0.28, 0.28, 0.28, 0.28, 0.28, 0.31, 0.31, 0.31,
             0.29, 0.29, 0.28, 0.30, 0.28, 0.25, 0.25, 0.26, 0.22, 0.21],

    'H_24': [0.25, 0.28, 0.29, 0.30, 0.31, 0.32, 0.32, 0.34, 0.35, 0.35,
             0.34, 0.36, 0.35, 0.38, 0.36, 0.34, 0.36, 0.30, 0.33, 0.33], 

    'H_22': [0.23, 0.25, 0.25, 0.26, 0.26, 0.25, 0.24, 0.26, 0.27, 0.28,
             0.27, 0.28, 0.27, 0.28, 0.28, 0.26, 0.26, 0.26, 0.26, 0.25],

    'H_20': [0.18, 0.21, 0.22, 0.22, 0.21, 0.22, 0.23, 0.25, 0.28, 0.28,
             0.28, 0.28, 0.29, 0.31, 0.31, 0.31, 0.31, 0.32, 0.32, 0.31],

    'H_16': [0.15, 0.18, 0.18, 0.19, 0.19, 0.21, 0.21, 0.22, 0.23, 0.23,
             0.23, 0.23, 0.23, 0.23, 0.28, 0.25, 0.23, 0.22, 0.22, 0.22],
             
    'H_8':  [0.05, 0.13, 0.11, 0.08, 0.09, 0.08, 0.07, 0.09, 0.08, 0.09,
             0.07, 0.07, 0.07, 0.07, 0.08, 0.07, 0.08, 0.07, 0.08, 0.08],
}

# 2. CREATE DATAFRAME
df = pd.DataFrame(data)
df_heatmap = df.set_index('Epoch').T 

# Reorder: 64 at top, 8 at bottom
row_order = ['H_64', 'H_32', 'H_28', 'H_26', 'H_24', 'H_22', 'H_20', 'H_16', 'H_8']
df_heatmap = df_heatmap.reindex(row_order)

# 3. PLOT
plt.figure(figsize=(14, 7))
sns.heatmap(df_heatmap, annot=True, fmt=".2f", cmap="RdYlGn", 
            linewidths=.5, cbar_kws={'label': 'Pearson Correlation (R)'},
            vmin=0.0, vmax=0.40) 

plt.title('Sensitivity Analysis: Hidden Dimension vs. Training Epoch (Verified)', fontsize=16, pad=20)
plt.xlabel('Training Epoch', fontsize=12)
plt.ylabel('Hidden Dimension', fontsize=12)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{save_folder}/{file_name}", dpi=300, bbox_inches='tight')
plt.show()


import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np


# 0. Save

output_dir = '01_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load test result

test_result = pd.read_csv('../01_Model/00_Output/df_test_plus_predictions.csv')


# 2. Scatter Plot (DeltaG vs DeltaG_predicted)

fig, ax = plt.subplots(figsize=(8, 8))

ax.plot(
    [-30, 0],
    [-30, 0],
    color='black',
    alpha=0.5,
    linestyle='--'
)
ax.scatter(
    x=test_result['DeltaG'],
    y=test_result['DeltaG_predicted'],
    alpha=0.8,
    s=20,
)

ax.set_xlim(-30, 0)
ax.set_ylim(-30, 0)
ax.set_xticks(np.arange(-30, 1, 2))
ax.set_yticks(np.arange(-30, 1, 2))

ax.set_xlabel(r'Reference $\Delta G$ (kJ/mol)')
ax.set_ylabel(r'Predicted $\Delta G$ (kJ/mol)')
ax.set_title(f'[DeltaG]: Reference vs Predicted')

ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'scatter_plot_ref_vs_pred.png'))
plt.close()
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

# 1. Load test result

test_result = pd.read_csv(
    '../02_Model/00_Output/pu_total_test_plus_score.gz',
    compression='gzip'
)


# 2. Scatter Plot of scores

cases = {
    'Filtered': 'score_filtered',
    'Expanded': 'score_expanded'
}

result_p = test_result[test_result['label'] == 1]
result_u = test_result[test_result['label'] == 0]

# --- save directory ---
output_dir = '00_Output'
os.makedirs(output_dir, exist_ok=True)

# --- vs baseline ---
for name, col in cases.items():

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(
        [0, 1.05],
        [0, 1.05],
        color='black',
        alpha=0.7,
        linestyle='--'
    )
    ax.scatter(
        x=result_u['score_baseline'],
        y=result_u[col],
        s=10,
        c='blue',
        alpha=0.5,
        label='Unlabeled'
    )
    ax.scatter(
        x=result_p['score_baseline'],
        y=result_p[col],
        s=15,
        c='red',
        alpha=0.5,
        label='Known Positive'
    )

    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(np.arange(0, 1.1, 0.1))
    ax.set_yticks(np.arange(0, 1.1, 0.1))

    ax.set_xlabel('Baseline Score')
    ax.set_ylabel(f'{name} Score')
    ax.set_title(f'Scatter Plot Baseline vs {name}')

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'Scores_Baseline_vs_{name}.png'))
    plt.close()

# --- filtered vs expanded ---
fig, ax = plt.subplots(figsize=(6, 6))

ax.plot(
        [0, 1.05],
        [0, 1.05],
        color='black',
        alpha=0.7,
        linestyle='--'
)
ax.scatter(
    x=result_u['score_filtered'],
    y=result_u['score_expanded'],
    s=10,
    c='blue',
    alpha=0.5,
    label='Unlabeled'
)
ax.scatter(
    x=result_p['score_filtered'],
    y=result_p['score_expanded'],
    s=15,
    c='red',
    alpha=0.5,
    label='Known Positive'
)

ax.set_xlim(0, 1.05)
ax.set_ylim(0, 1.05)
ax.set_xticks(np.arange(0, 1.1, 0.1))
ax.set_yticks(np.arange(0, 1.1, 0.1))

ax.set_xlabel('Filtered Score')
ax.set_ylabel('Expanded Score')
ax.set_title('Scatter Plot Filtered vs Expanded')

ax.legend()
ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Scores_Filtered_vs_Expanded.png'))
plt.close()
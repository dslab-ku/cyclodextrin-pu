import pandas as pd
import os


# 0. Save

output_dir = '03_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load test result

test_result = pd.read_csv(
    '../02_Model/00_Output/pu_total_test_plus_score.gz',
    compression='gzip'
)


# 2. Extract U top-10% for each model

# --- models ---
models = {
    'Baseline': 'score_baseline',
    'Filtered': 'score_filtered',
    'Expanded': 'score_expanded'
}

top10_dfs = []

for name, col in models.items():

    u_sorted = test_result[
        test_result['label'] == 0
    ].sort_values(col, ascending=False)

    n_top10 = round(len(u_sorted) * 10 / 100)
    u_top10 = u_sorted.head(n_top10)

    top10_dfs.append(u_top10)
    u_top10.to_csv(os.path.join(output_dir, f'U_top10_{name}.csv'), index=False)


# 3. Concatenate the three top-10% DataFrames

u_top10_all = pd.concat(top10_dfs).drop_duplicates()
u_top10_all.to_csv(os.path.join(output_dir, 'U_top10_All.csv'), index=False)
import pandas as pd
import os
import numpy as np


# 0. Save

output_dir = '07_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load csv

# --- test result ---
test_result = pd.read_csv(
    '../02_Model/00_Output/pu_total_test_plus_score.gz',
    compression='gzip'
)

# --- top-10 % Unlabeled pairs ---
u_top10_baseline = pd.read_csv('./03_Output/U_top10_Baseline.csv')
u_top10_filtered = pd.read_csv('./03_Output/U_top10_Filtered.csv')
u_top10_expanded = pd.read_csv('./03_Output/U_top10_Expanded.csv')

# --- Docking succeeded pairs ---
u_top10_result = pd.read_csv('./06_Output/u_top10_succeeded_plus_dock_result.csv')

# --- conformation generation failed Guests ---
failed_df = pd.read_csv('./04_Output/failed_df.csv')


# 2. Merge docking result to u_top10 df

keys = list(
    set(u_top10_result.columns)
    &
    set(u_top10_baseline.columns)
)

u_top10_baseline = u_top10_baseline.merge(
    u_top10_result[keys + ['passed']],
    how='left',
    on=keys
)
u_top10_filtered = u_top10_filtered.merge(
    u_top10_result[keys + ['passed']],
    how='left',
    on=keys
)
u_top10_expanded = u_top10_expanded.merge(
    u_top10_result[keys + ['passed']],
    how='left',
    on=keys
)

# --- Print passed == NaN pairs ---
print('-' * 50)
print(f'[Baseline NaN]: {len(u_top10_baseline[u_top10_baseline.isnull().any(axis=1)])}')
print(f'[Filtered NaN]: {len(u_top10_filtered[u_top10_filtered.isnull().any(axis=1)])}')
print(f'[Expanded NaN]: {len(u_top10_expanded[u_top10_expanded.isnull().any(axis=1)])}')
print('-' * 50)

# --- Replace NaN to -1.0 ---
u_top10_baseline = u_top10_baseline.fillna({'passed': np.float64(-1)})
u_top10_filtered = u_top10_filtered.fillna({'passed': np.float64(-1)})
u_top10_expanded = u_top10_expanded.fillna({'passed': np.float64(-1)})

# --- Save dataframes ---
u_top10_baseline.to_csv(os.path.join(output_dir, 'u_top10_baseline.csv'), index=False)
u_top10_filtered.to_csv(os.path.join(output_dir, 'u_top10_filtered.csv'), index=False)
u_top10_expanded.to_csv(os.path.join(output_dir, 'u_top10_expanded.csv'), index=False)


# 3. Calculate Ratio@k

# --- number of top-k % pairs in the U test set ---
n_top_k_list = [
    round(len(test_result[test_result['label'] == 0]) * k / 100)
    for k in [0.5, 1, 5, 10]
]

results = []

for name, df in {
    'Baseline': u_top10_baseline,
    'Filtered': u_top10_filtered,
    'Expanded': u_top10_expanded
}.items():

    for n_top_k in n_top_k_list:

        df_sorted = df.head(n_top_k)

        # --- Ratio@k ---
        ratio_at_k = (df_sorted['passed'] == 1).sum() / n_top_k

        # --- Falied@k ---
        failed_at_k = (df_sorted['passed'] == -1).sum() / n_top_k

        results.append({
            'Model': name,
            'n_top_k': n_top_k,
            'n_passed': (df_sorted['passed'] == 1).sum(),
            'n_failed': (df_sorted['passed'] == -1).sum(),
            'Ratio@k': ratio_at_k,
            'Failed@k': failed_at_k
        })

results = pd.DataFrame(data=results)

results.to_csv(os.path.join(output_dir, 'results.csv'), index=False)
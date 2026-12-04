import pandas as pd
import os
import numpy as np


# 1. Load pu_total_train df & Prepare u_total_train df

pu_total_train = pd.read_csv(
    '../00_Baseline_and_Filtered/01_Output/pu_total_train.gz'
    compression='gzip'
)

u_total_train = pu_total_train[pu_total_train['label'] == 0]

del pu_total_train


# 2. Pick up representative guest molecules for docking

# --- Store representative pairs ---
representatives = []

for cluster_id, df in u_total_train.groupby('cluster'):

    # --- Total number of unique guest molecules in the cluster ---
    cluster_size = df['StandardSMILES'].nunique()

    # --- Number of representatives (10% of the cluster size) ---
    n_pick = max(1, int(np.round(cluster_size * 0.3)))

    # --- Randomly sample representative guest molecules ---
    sampled_smiles = (
        df['StandardSMILES']
        .drop_duplicates()
        .sample(n=n_pick, random_state=42)
    )

    # --- Keep all host-guest pairs for the sampled guests ---
    representatives.append(
        df[df['StandardSMILES'].isin(sampled_smiles)]
    )

    # --- Print sampling summary ---
    print("-" * 50)
    print(
    f'Cluster {cluster_id:3d}: '
    f'{cluster_size:3d} molecules '
    f'-> {n_pick:3d} representatives'
    )

# --- Merge representative pairs ---
representative_df = pd.concat(
    representatives,
    ignore_index=True
)


# 3. Save the dataframe

output_dir = 'Representatives'
os.makedirs(output_dir, exist_ok=True)

representative_df.to_csv(os.path.join(output_dir, 'representative_df.csv'), index=False)
import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold


# 1. Load filtered_native_df

filtered_native_df = pd.read_csv('00_Output/filtered_native_df.csv')


# 2. Clustering Guests in the dataset

# --- Pick up unique StandardSMILES ---
smiles_set = sorted(set(filtered_native_df['StandardSMILES']))

# --- Calculate morgan fingerprints ---
mgen = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    countSimulation=False,
    includeChirality=False,
    useBondTypes=True,
    fpSize=2048
)

fps = []
for smiles in smiles_set:
    mol = Chem.MolFromSmiles(smiles)
    fp = mgen.GetFingerprint(mol)
    fps.append(fp)

# --- Reduce the dimensionality of the molecular Morgan fingerprints ---
embedding = umap.UMAP(
    n_components=20,
    n_neighbors=50,
    min_dist=0.0,
    metric='jaccard',
    densmap=False,
    random_state=42
    ).fit_transform([np.asarray(fp) for fp in fps])

# --- clustering ---
k_means = KMeans(
    n_clusters=120,
    n_init=50,
    max_iter=500,
    random_state=42
)
clusters = k_means.fit_predict(embedding)

cluster_df = pd.DataFrame({
    'StandardSMILES': smiles_set,
    'cluster': clusters
})

# --- Add cluster column to P & filtered_native_df ---
filtered_native_df = filtered_native_df.merge(
    cluster_df,
    on='StandardSMILES',
    how='left'
)


# 3. Split dataframe into train set & test set

sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    sgkf.split(
        filtered_native_df,
        y=filtered_native_df['Host'],
        groups=filtered_native_df['cluster']
    )
)

df_train = filtered_native_df.iloc[train_idx].reset_index(drop=True)
df_test = filtered_native_df.iloc[test_idx].reset_index(drop=True)

# --- Check details of the train set & test set ---
print()
print(
    f'n_train={len(df_train)}, '
    f'n_test={len(df_test)}'
)
print()

print('Original:')
print(filtered_native_df['Host'].value_counts(normalize=True))

print('\nTrain:')
print(df_train['Host'].value_counts(normalize=True))

print('\nTest:')
print(df_test['Host'].value_counts(normalize=True))


# 4. Save dataframes

# --- save directory ---
output_dir = '01_Output'
os.makedirs(output_dir, exist_ok=True)

cluster_df.to_csv(os.path.join(output_dir, 'cluster_df.csv'), index=False)

df_train.to_csv(os.path.join(output_dir, 'df_train.csv'), index=False)
df_test.to_csv(os.path.join(output_dir, 'df_test.csv'), index=False)
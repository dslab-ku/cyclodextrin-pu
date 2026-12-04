import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold


# 1. Load positive_df & sampled_df

# --- P ---
p_df = pd.read_csv(
    './00_Output/positive_df.csv'
)

# --- U total ---
sampled_df = pd.read_csv(
    '../../../Data/Unlabeled/Processed/sampled_df.gz',
    compression='gzip'
)


# 2. Clustering guests in P & U total(sampled_df)

# --- Pick up unique StandardSMILES from P & U total ---
smiles_set = sorted(set(p_df['StandardSMILES']) | set(sampled_df['StandardSMILES']))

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
    n_neighbors=100,
    min_dist=0.0,
    metric='jaccard',
    densmap=False,
    random_state=42
    ).fit_transform([np.asarray(fp) for fp in fps])

# --- clustering ---
k_means = KMeans(
    n_clusters=540,
    n_init=50,
    max_iter=500,
    random_state=42
)
clusters = k_means.fit_predict(embedding)

cluster_df = pd.DataFrame({
    'StandardSMILES': smiles_set,
    'cluster': clusters
})

# --- Add cluster column to P & U total df ---
p_df = p_df.merge(
    cluster_df,
    on='StandardSMILES',
    how='left'
)

sampled_df = sampled_df.merge(
    cluster_df,
    on='StandardSMILES',
    how='left'
)


# 3. Build P + U total df

# --- Prepare U total from sampled_df & cyd_df ---
sampled_df = sampled_df.rename(columns={'CID': 'Guest'})

cyd_df = p_df[
    ['Host', 'StandardSMILES_Host']
].drop_duplicates().reset_index(drop=True)

u_total = sampled_df.merge(
    cyd_df,
    how='cross'
)
u_total['label'] = 0
u_total = u_total.drop(columns=['SMILES', 'MolWt'])

# --- Concatenate P & U total df ---
pu_total = pd.concat([p_df, u_total])


# 4. Split P & U total df

# --- Add class column to pu_total_df ---
host_ids = {
    f'{host}': id 
    for id, host in enumerate(p_df['Host'].unique())
}

pu_total['class'] = (
    pu_total['Host'].map(host_ids) * 2
    + pu_total['label']
)

# --- Split df ---
sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    sgkf.split(
        X=pu_total,
        y=pu_total['class'],
        groups=pu_total['cluster']
    )
)

pu_total_train = pu_total.iloc[train_idx].reset_index(drop=True)
pu_total_test = pu_total.iloc[test_idx].reset_index(drop=True)

# --- crosstab ---
print(f'[Total] Pairs: {len(pu_total)}')
print()
print(pd.crosstab(
    pu_total['Host'],
    pu_total['label'],
    normalize='all'
))
print()

print(f'[Train] Pairs: {len(pu_total_train)}')
print()
print(pd.crosstab(
    pu_total_train['Host'],
    pu_total_train['label'],
    normalize='all'
))
print()

print(f'[Test] Pairs: {len(pu_total_test)}')
print()
print(pd.crosstab(
    pu_total_test['Host'],
    pu_total_test['label'],
    normalize='all'
))
print()


# 5. Save dataframes

# --- save directory ---
output_dir = '01_Output'
os.makedirs(output_dir, exist_ok=True)

cluster_df.to_csv(os.path.join(output_dir, 'cluster_df.gz'), compression='gzip', index=False)

pu_total.to_csv(os.path.join(output_dir, 'pu_total.gz'), compression='gzip', index=False)
pu_total_train.to_csv(os.path.join(output_dir, 'pu_total_train.gz'), compression='gzip', index=False)
pu_total_test.to_csv(os.path.join(output_dir, 'pu_total_test.gz'), compression='gzip', index=False)
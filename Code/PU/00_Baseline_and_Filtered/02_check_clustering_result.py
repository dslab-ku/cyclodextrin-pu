import pandas as pd
import os
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
import numpy as np
import matplotlib.pyplot as plt


# 0. Prepare save directory
output_dir = '02_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load csv files

cluster_df = pd.read_csv(
    os.path.join('01_Output', 'cluster_df.gz'),
    compression='gzip'
)

pu_total_train = pd.read_csv(
    os.path.join('01_Output', 'pu_total_train.gz'),
    compression='gzip'
)

pu_total_test = pd.read_csv(
    os.path.join('01_Output', 'pu_total_test.gz'),
    compression='gzip'
)

# 2. Plot Histogram of Cluster Sizes

# --- Count the number of molecules in each cluster ---
cluster_sizes = cluster_df["cluster"].value_counts()

n_singletons = (cluster_sizes.values == 1).sum()

print()
print(f'[Max Size]: {np.max(cluster_sizes.values)}')
print(f'[Min Size]: {np.min(cluster_sizes.values)}')
print(f'[Number of singleton clusters]: {n_singletons}')
print()

# --- Plot the histogram of cluster sizes ---
fig, ax = plt.subplots(figsize=(6, 4))

ax.hist(
    cluster_sizes.values,
    bins=np.arange(0, 220, 20)
)

ax.set_xlim(0, 200)
ax.set_xticks(np.arange(0, 220, 20))

ax.set_xlabel('Number of molecules per cluster')
ax.set_ylabel('Number of clusters')
ax.set_title('Histogram of Cluster Sizes')

ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cluster_size_hist.png'))
plt.close()


# 3. Check the structual overlap between train set & test set

train_df = pu_total_train[
    ['StandardSMILES', 'label', 'cluster']
].drop_duplicates(subset=['StandardSMILES'])

test_df = pu_total_test[
    ['StandardSMILES', 'label', 'cluster']
].drop_duplicates(subset=['StandardSMILES'])


# --- Prepare train & test molecules ---
train_molecules = train_df['StandardSMILES'].tolist()
test_molecules = test_df['StandardSMILES'].tolist()

# --- Calculate Morgan fingerprints ---
mgen = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    countSimulation=False,
    includeChirality=False,
    useBondTypes=True,
    fpSize=2048
)

def calc_morgan_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mgen.GetFingerprint(mol)

train_fps = [
    calc_morgan_fp(smiles)
    for smiles in train_molecules
]
test_fps = [
    calc_morgan_fp(smiles)
    for smiles in test_molecules
]

# --- Calculate maximum Tc between test and train molecules ---
max_tc_values_test = []

tc_1_counts = 0

for test_idx, fp in enumerate(test_fps):

    tc_values = DataStructs.BulkTanimotoSimilarity(
        fp,
        train_fps
    )

    tc_values = np.asarray(tc_values)

    max_tc = tc_values.max()
    max_tc_values_test.append(max_tc)

    if max_tc == 1.0:
        tc_1_counts += 1

        # --- Print all train molecules with Tc = 1.0 for the current test molecule ---
        train_indices = np.where(tc_values == 1.0)[0]

        for train_idx in train_indices:
            print('Tc = 1.0 pair')
            print(f'Test molecule : {test_molecules[test_idx]}')
            print(f'Train molecule: {train_molecules[train_idx]}')
            print('-' * 80)

print()
print(f'Test molecules: {len(test_fps)}')
print(f'Max Tc: {max(max_tc_values_test)}')
print(f'Max Tc = 1.0 count: {tc_1_counts}')
print()

# --- Plot histogram of max Ts ---
fig, ax = plt.subplots(figsize=(6, 4))

ax.hist(
    max_tc_values_test,
    bins=np.arange(0.0, 1.1, 0.1)
)

ax.set_xlim(0.0, 1.0)

ax.set_xticks(np.arange(0.0, 1.1, 0.1))

ax.set_xlabel('Maximum Tanimoto similarity to training set')
ax.set_ylabel('Test molecules')
ax.set_title('Histogram of Maximum Tanimoto Similarity')

ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'max_tc_test_train_histogram.png'))
plt.close()
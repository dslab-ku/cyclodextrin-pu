import pandas as pd
import os
import glob
from rdkit import Chem

# --- Import my functions ---
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.getcwd(), "../../")
)
sys.path.append(PROJECT_ROOT)

from Data.Utils.processing.element_filtering import element_filtering
from Data.Utils.processing.standardize_smiles import standardize_smiles


# 1. Load csv files in Filtered_Chunk & concatenate dataframes

csv_files = sorted(glob.glob(os.path.join('Filtered_Chunks', '*.gz')))

filtered_df = pd.concat(
    [pd.read_csv(file, compression='gzip') for file in csv_files],
    ignore_index=True
)


# 2. Drop duplicates in filtered_df

# --- Drop duplicates in sampled_df ---
filtered_df = filtered_df.drop_duplicates(subset=['SMILES']).reset_index(drop=True)

# --- Drop observed compounds in sampled_df ---

# --- Get observed smiles list ---
original_df = pd.read_csv('../Positive/Original/CDEnrichedData.csv').drop(columns=['Unnamed: 0'])

host_list = [
    'alpha-cyclodextrin',
    'beta-cyclodextrin',
    'gamma-cyclodextrin'
]
native_df = pd.concat([original_df[original_df['Host'] == host] for host in host_list])

observed_smiles = set()

for smiles in native_df['IsomericSMILES'].unique():
    if not element_filtering(smiles):
        continue
    
    standard_smiles = standardize_smiles(
        smiles,
        uncharge=True,
        stereochemistry=False
    )
    observed_smiles.add(standard_smiles)

# --- Add ParentSMILES column to sampled_df ---
filtered_df['ParentSMILES'] = (
    filtered_df['SMILES']
    .apply(
        lambda x:
        standardize_smiles(
            x,
            uncharge=True,
            stereochemistry=False
        )
    )
)

# --- Remove standardization failures ---
filtered_df = filtered_df.dropna(subset=['ParentSMILES'])

# --- Drop observed compounds in sampled_df ---
filtered_df = filtered_df[
    ~filtered_df['ParentSMILES'].isin(observed_smiles)
].reset_index(drop=True)

# --- Save total compounds before random sampling ---
filtered_df.to_csv('./filtered_df_total.gz', compression='gzip', index=False)


# 3. Sample compounds at random from filtered_df_total

# --- sampling ---
n_compounds = 20000
sampled_df = filtered_df.sample(n=n_compounds, random_state=42)

# --- Add StandardSMILES column to sampled_df ---
sampled_df['StandardSMILES'] = sampled_df['SMILES'].apply(standardize_smiles)
sampled_df = sampled_df[
    ['CID', 'SMILES', 'StandardSMILES', 'ParentSMILES', 'MolWt']
].copy()

# --- save ---
os.makedirs('./Processed', exist_ok=True)
sampled_df.to_csv('./Processed/sampled_df.gz', compression='gzip', index=False)
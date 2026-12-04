import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import Descriptors


# 1. Read the CID-SMILES.gz file from Pubchem

cid_smiles_df = pd.read_csv(
    './Original/CID-SMILES.gz',
    sep='\t',
    names=['CID', 'SMILES'],
    usecols=['CID', 'SMILES'],
    compression='gzip',
    dtype={
        'CID': 'int64',
        'SMILES': 'string'
    },
    chunksize=100000
)


# 2. Sample allowed compounds

# --- element filter ---
allowed = {
    1, 6, 7, 8, # H, C, N, O
    15, 16, # P, S 
    9, 17, 35, 53 # F, Cl, Br, I
}

# --- save directory ---
output_dir = './Filtered_Chunks'
os.makedirs(output_dir, exist_ok=True)

for chunk_idx, chunk in enumerate(cid_smiles_df):

    filtered_rows = []
    
    for cid, smiles in zip(chunk['CID'], chunk['SMILES']):

        # --- Convert smiles to mol object(sanitize check on) ---
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        
        # --- fragment check ---
        if len(Chem.GetMolFrags(mol)) != 1:
            continue
        
        # --- element check ---
        if any(atom.GetAtomicNum() not in allowed
               for atom in mol.GetAtoms()):
            continue

        # --- MolWt check ---
        MolWt = Descriptors.ExactMolWt(mol)
        if MolWt > 600:
            continue
        
        filtered_rows.append((cid, smiles, MolWt))
    
    filtered_df = pd.DataFrame(
        filtered_rows,
        columns=['CID', 'SMILES', 'MolWt']
    )

    filtered_df.to_csv(
        os.path.join(output_dir, f'filtered_chunk_{chunk_idx:05d}.gz'),
        index=False,
        compression='gzip'
    )

    print(
        f'Chunk {chunk_idx}: '
        f'{len(filtered_df):,} compounds saved'
    )
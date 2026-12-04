import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import AllChem
import subprocess


# 1. Load csv

u_top10_all = pd.read_csv('./03_Output/U_top10_All.csv')


# 2. Prepare SDF & PDBQT of Guest molecules

base_dir = 'Guest_3D'
os.makedirs(base_dir, exist_ok=True)

succeeded_molecules = set()
failed_molecules = set()

unique_guests = u_top10_all[['Guest', 'StandardSMILES']].drop_duplicates()

for _, row in unique_guests.iterrows():

    name = row['Guest']
    smiles = row['StandardSMILES']

    # --- save directory ---
    save_dir = os.path.join(base_dir, f'{name}')
    os.makedirs(save_dir, exist_ok=True)

    # --- Generate conformation using RDKit ---
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    
    emb_result = AllChem.EmbedMolecule(mol, params)
    
    if emb_result == -1:
        print("-" * 50)
        print(f'[Guest]: {name}')
        print('[Error]: Conformer Generation failed')
        print("-" * 50)
        
        failed_molecules.add(name)
        
        continue

    # --- Minimization ---
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)

    # --- Save SDF ---
    sdf_file = os.path.join(save_dir, f'{name}.sdf')
    with Chem.SDWriter(sdf_file) as w:
        w.write(mol)

    # --- Convert SDF to PDBQT using OpenBabel ---
    pdbqt_file = os.path.join(save_dir, f'{name}.pdbqt')
    
    conv_command = [
        'obabel',
        sdf_file,
        '-O', pdbqt_file,
        '--partialcharge', 'gasteiger'
    ]
    
    try:
        conv_result = subprocess.run(
            conv_command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
    
    except subprocess.CalledProcessError as e:
        print("-" * 50)
        print(f'[Guest]: {name}')
        print('[Error]: PDBQT conversion failed')
        print(e.stderr)
        print("-" * 50)
    
        failed_molecules.add(name)
    
        continue
    
    succeeded_molecules.add(name)

succeeded_df = unique_guests[unique_guests['Guest'].isin(succeeded_molecules)]
failed_df = unique_guests[unique_guests['Guest'].isin(failed_molecules)]

output_dir = '04_Output'
os.makedirs(output_dir, exist_ok=True)

succeeded_df.to_csv(os.path.join(output_dir, 'succeeded_df.csv'), index=False)
failed_df.to_csv(os.path.join(output_dir, 'failed_df.csv'), index=False)

print("-" * 50)
print(f'[Succeeded Molecules]: {len(succeeded_molecules)}')
print(f'[Failed Molecules]: {len(failed_molecules)}')
print("-" * 50)
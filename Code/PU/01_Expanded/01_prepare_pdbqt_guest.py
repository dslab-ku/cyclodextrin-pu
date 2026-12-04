import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import AllChem
import subprocess


# 1. Load representative_df

representative_df = pd.read_csv('./Representatives/representative_df.csv')


# 2. Make PDBQT

base_dir = 'Representatives_3D'
os.makedirs(base_dir, exist_ok=True)

df_iters = representative_df[
    ['Guest', 'StandardSMILES', 'cluster']
].drop_duplicates(subset=['Guest'])

succeeded_molecules = set()
failed_molecules = set()

for _, row in df_iters.iterrows():

    name = row['Guest']
    smiles = row['StandardSMILES']
    cluster_id = row['cluster']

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
        print(f'[Cluster]: {cluster_id:3d}')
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
        print(f'[Cluster]: {cluster_id:3d}')
        print(f'[Guest]: {name}')
        print('[Error]: PDBQT conversion failed')
        print(e.stderr)
        print("-" * 50)

        failed_molecules.add(name)

        continue

    succeeded_molecules.add(name)


# 3. Split representative_df into rep_succeeded_df & rep_failed_df

rep_succeeded_df = representative_df[representative_df['Guest'].isin(succeeded_molecules)]
rep_failed_df = representative_df[representative_df['Guest'].isin(failed_molecules)]

rep_succeeded_df.to_csv('./Representatives/rep_succeeded_df.csv', index=False)
rep_failed_df.to_csv('./Representatives/rep_failed_df.csv', index=False)

print("-" * 50)
print(f'[Succeeded Molecules]: {len(succeeded_molecules)}')
print(f'[Failed Molecules]: {len(failed_molecules)}')
print("-" * 50)
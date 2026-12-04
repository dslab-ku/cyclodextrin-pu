import pandas as pd
import os
import glob
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
import subprocess


# 1. Load rep_succeeded_df

rep_succeeded_df = pd.read_csv('./Representatives/rep_succeeded_df.csv')


# 2. Prepare receptors and centroid coordinates

host_info = {}

hosts = glob.glob('../../../Data/CyD_3D/SDF_Host/*.sdf')

for sdf_file in hosts:

    host = os.path.splitext(os.path.basename(sdf_file))[0]

    # --- Read SDF ---
    mol = Chem.SDMolSupplier(sdf_file, removeHs=False)[0]

    conf = mol.GetConformer()

    centroid = rdMolTransforms.ComputeCentroid(conf)

    # --- Corresponding receptor PDBQT ---
    receptor = f'../../../Data/CyD_3D/PDBQT_Host/{host}.pdbqt'

    host_info[host] = {
        'receptor': receptor,
        'center_x': centroid.x,
        'center_y': centroid.y,
        'center_z': centroid.z
    }


# 3. Run docking simulation

failed_pairs = []

for _, row in rep_succeeded_df.iterrows():

    host = row['Host']
    guest = row['Guest']

    receptor = host_info[host]['receptor']
    ligand = f'./Representatives_3D/{guest}/{guest}.pdbqt'

    # --- Output directory & file ---
    out_dir = f'./Rep_3D_Out/{guest}'
    os.makedirs(out_dir, exist_ok=True)

    out_pdbqt = os.path.join(
        out_dir,
        f'{host}_{guest}_out.pdbqt'
    )

    # --- log file ---
    log_file = os.path.join(
        out_dir,
        f'{host}_{guest}.log'
    )

    docking_command = [
        'vina',
        '--receptor', receptor,
        '--ligand', ligand,
        '--scoring', 'vina',
        '--center_x', str(host_info[host]['center_x']),
        '--center_y', str(host_info[host]['center_y']),
        '--center_z', str(host_info[host]['center_z']),
        '--size_x', '60',
        '--size_y', '60',
        '--size_z', '60',
        '--seed', '42',
        '--exhaustiveness', '32',
        '--num_modes', '15',
        '--energy_range', '5',
        '--out', out_pdbqt
    ]

    with open(log_file, 'w') as f:
        try:
            subprocess.run(
                docking_command,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
                text=True
            )

        except subprocess.CalledProcessError as e:
            print("-" * 50)
            print(f'[Host]: {host}')
            print(f'[Guest]: {guest}')
            print('[Error]: Docking failed')
            print("-" * 50)

            failed_pairs.append((host, guest))

            continue

rep_docking_failed_df = pd.DataFrame(
    failed_pairs,
    columns=['Host', 'Guest']
)
rep_docking_failed_df.to_csv('./Representatives/rep_docking_failed_df.csv', index=False)
print(f'[Docking Failed Pairs]: {len(rep_docking_failed_df)}')
import glob
import subprocess
import os


# 1. Optimize conformations for Docking

sdf_files = glob.glob(os.path.join('SDF_Hopt', '*_Hopt.sdf'))

# --- output directory ---
sdf_dir = 'SDF_Host'
os.makedirs(sdf_dir, exist_ok=True)

for file in sdf_files:

    # --- output file name ---
    basename = os.path.basename(file)
    out_file = os.path.join(
        sdf_dir,
        basename.replace('_Hopt', '')
    )

    min_command = [
        'obabel',
        file,
        '-O', out_file,
        '--ff', 'MMFF94',
        '--minimize',
        '--steps', '500'
    ]

    try:
        min_result = subprocess.run(
            min_command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        print(f'Optimized: {file} -> {out_file}')

    except subprocess.CalledProcessError as e:
        print(f'Error optimizing {file}')
        print(e.stderr)


# 2. Convert SDF to PDBQT for Docking

sdf_hosts = glob.glob('./SDF_Host/*.sdf')

# --- output directory ---
pdbqt_dir = 'PDBQT_Host'
os.makedirs(pdbqt_dir, exist_ok=True)

for file in sdf_hosts:
    basename = os.path.basename(file)
    out_file = os.path.join(
        pdbqt_dir,
        basename.replace('.sdf', '.pdbqt')
    )

    conv_command = [
        'obabel',
        file,
        '-O', out_file,
        '--partialcharge', 'gasteiger',
        '-xr'
    ]

    subprocess.run(conv_command, check=True)
    print(f'Converted: {file} -> {out_file}')
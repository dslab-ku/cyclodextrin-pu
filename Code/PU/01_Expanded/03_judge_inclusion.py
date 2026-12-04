import pandas as pd
import os
import numpy as np

# --- Import my functions ---
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.getcwd(), "../../../")
)
sys.path.append(PROJECT_ROOT)

from Code.Utils.inclusion_judgement.inclusion import geometric_info, extract_vina_scores


# 1. Load rep_succeeded_df

rep_succeeded_df = pd.read_csv('./Representatives/rep_succeeded_df.csv')


# 2. Judge inclusion per pair

new_labels = []
new_classes = []

total_modes = []
n_geometric_passed = []
geometric_passed_ratios = []
top1_ratios = []
top3_ratios = []
top5_ratios = []

# --- inner ratio thresholds ---
thresholds = {
    'alpha-cyclodextrin': 0.85,
    'beta-cyclodextrin': 0.90,
    'gamma-cyclodextrin': 0.95
}

for _, row in rep_succeeded_df.iterrows():

    host = row['Host']
    guest = row['Guest']

    sdf_host = f'../../../Data/CyD_3D/SDF_Host/{host}.sdf'
    pdbqt_guest = os.path.join(
        'Rep_3D_Out',
        f'{guest}',
        f'{host}_{guest}_out.pdbqt'
    )

    # --- geometric information of 15 binding modes ---
    ratio_dict = geometric_info(sdf_host=sdf_host, pdbqt_guest=pdbqt_guest)

    vina_scores = extract_vina_scores(pdbqt_guest)
    scores = [score for _, score in vina_scores]
    scores = np.asarray(scores)

    if (scores >= 0).sum() > 0:
        print(f'[{host}-{guest}]: Warning')


    # --- total number of binding modes ---
    n_modes = len(ratio_dict['inner_ratios'])
    total_modes.append(n_modes)

    if n_modes != 15:
        print(f'{host}-{guest} pair: n_modes = {n_modes}')

    # --- geometric inclusion judgement ---
    geometric_included = []

    for i in range(n_modes):
        
        # --- geometric criteria ---
        inner_ratio = ratio_dict['inner_ratios'][i]
        z_inner_ratio = ratio_dict['z_inner_ratios'][i]
        z_lower_outer_ratio = ratio_dict['z_lower_outer_ratios'][i]
        z_upper_outer_ratio = ratio_dict['z_upper_outer_ratios'][i]
    
        geometric_criteria = (
            (inner_ratio >= thresholds[host])
            and
            (
                (z_inner_ratio > 0 and z_lower_outer_ratio > 0 and z_upper_outer_ratio > 0)
                or
                (z_inner_ratio >= 0.5)
            )
        )
    
        if geometric_criteria:
            geometric_included.append(1)
        else:
            geometric_included.append(0)
    
    geometric_included = np.asarray(geometric_included)
    n_geometric_passed.append((geometric_included == 1).sum())

    # --- geometric passed ratio ---
    geometric_passed_ratios.append((geometric_included == 1).sum() / n_modes)

    # --- Check top-k result ---
    top1_result = geometric_included[0]
    top3_results = geometric_included[:3]
    top5_results = geometric_included[:5]

    top1_ratio = top1_result
    top1_ratios.append(top1_ratio)
        
    top3_ratio = np.mean(top3_results)
    top3_ratios.append(top3_ratio)
        
    top5_ratio = np.mean(top5_results)
    top5_ratios.append(top5_ratio)

    # --- final judgement ---
    if (top1_ratio == 1) & (top3_ratio >= 2/3) & (top5_ratio >= 3/5):
        new_labels.append(1)
    else:
        new_labels.append(0)

# --- Save results ---
rep_succeeded_df['total_modes'] = total_modes
rep_succeeded_df['n_geometric_passed'] = n_geometric_passed
rep_succeeded_df['geometric_passed_ratio'] = geometric_passed_ratios
rep_succeeded_df['top1_ratio'] = top1_ratios
rep_succeeded_df['top3_ratio'] = top3_ratios
rep_succeeded_df['top5_ratio'] = top5_ratios
rep_succeeded_df['new_label'] = new_labels

host_ids = {
    f'{host}': id 
    for id, host in enumerate(rep_succeeded_df['Host'].unique())
}
rep_succeeded_df['new_class'] = (
    rep_succeeded_df['Host'].map(host_ids) * 2
    + rep_succeeded_df['new_label']
)

rep_succeeded_df.to_csv(
    './Representatives/rep_succeeded_df_plus_labels.gz',
    index=False,
    compression='gzip'
)

# --- details ---
print('-' * 50)
print(f'[Total Pairs]: {len(rep_succeeded_df)}')
print(f"[Included]: {len(rep_succeeded_df[rep_succeeded_df['new_label'] == 1])}")
print(f"[Not Included]: {len(rep_succeeded_df[rep_succeeded_df['new_label'] == 0])}")
print('-' * 50)

print('-' * 50)
print('[Alpha-CyD Included]')
print(
    len(rep_succeeded_df[
        (rep_succeeded_df['new_label'] == 1)
        &
        (rep_succeeded_df['Host'] == 'alpha-cyclodextrin')
    ])
)
print('[Beta-CyD Included]')
print(
    len(rep_succeeded_df[
        (rep_succeeded_df['new_label'] == 1)
        &
        (rep_succeeded_df['Host'] == 'beta-cyclodextrin')
    ])
)
print('[Gamma-CyD Included]')
print(
    len(rep_succeeded_df[
        (rep_succeeded_df['new_label'] == 1)
        &
        (rep_succeeded_df['Host'] == 'gamma-cyclodextrin')
    ])
)
print('-' * 50)

print('-' * 50)
rep_docked_df = rep_succeeded_df[rep_succeeded_df['new_label'] == 1]
print(rep_docked_df['cluster'].value_counts(normalize=True))
print('-' * 50)


# 3. Prepare P expanded + U remaining set

# --- Load PU total set ---
pu_total_train = pd.read_csv(
    '../00_Baseline_and_Filtered/01_Output/pu_total_train.gz',
    compression='gzip'
)

# --- Extract docking results only ---
original_cols = [
    'Host', 'Guest',
    'StandardSMILES', 'ParentSMILES','StandardSMILES_Host',
    'label', 'cluster', 'class' 
]
new_cols = ['new_label', 'new_class']

docking_results = rep_succeeded_df[original_cols + new_cols].copy()
docking_results['Guest'] = docking_results['Guest'].astype(str)

# --- Merge pu_total_train & docking results ---
pu_expanded_train = pu_total_train.merge(
    docking_results,
    how='left',
    on=original_cols
)

# --- Fill missing new labels/classes with original values ---
pu_expanded_train['new_label'] = (
    pu_expanded_train['new_label']
    .fillna(pu_expanded_train['label'])
    .astype(int)
)
pu_expanded_train['new_class'] = (
    pu_expanded_train['new_class']
    .fillna(pu_expanded_train['class'])
    .astype(int)
)

# --- Save pu_expanded_train ---
output_dir = 'Expanded'
os.makedirs(output_dir, exist_ok=True)

pu_expanded_train.to_csv(
    os.path.join(output_dir, 'pu_expanded_train.gz'),
    index=False,
    compression='gzip'
)

# --- Host-label distribution ---
print('-' * 50)
print(pd.crosstab(
    pu_expanded_train['Host'],
    pu_expanded_train['new_label'],
    normalize='all'
))
print('-' * 50)
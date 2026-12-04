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


# 1. Load csv

u_top10_all = pd.read_csv('./03_Output/U_top10_All.csv')
succeeded_df = pd.read_csv('./04_Output/succeeded_df.csv')

u_top10_succeeded = u_top10_all.merge(
    succeeded_df,
    on=['Guest', 'StandardSMILES'],
    how='inner'
)


# 2. Extract Vina scores

# --- save ---
min_scores = []
max_scores = []
med_scores = []
mean_scores = []
std_scores = []

for _, row in u_top10_succeeded.iterrows():

    host = row['Host']
    guest = row['Guest']

    output_pdbqt = os.path.join(
        './Guest_3D_Out',
        f'{guest}',
        f'{host}_{guest}_out.pdbqt'
    )

    vina_scores = extract_vina_scores(output_pdbqt)

    scores = [score for _, score in vina_scores]

    min_scores.append(np.min(scores))
    max_scores.append(np.max(scores))
    med_scores.append(np.median(scores))
    mean_scores.append(np.mean(scores))
    std_scores.append(np.std(scores))

u_top10_succeeded['vina_min'] = min_scores
u_top10_succeeded['vina_max'] = max_scores
u_top10_succeeded['vina_median'] = med_scores
u_top10_succeeded['vina_mean'] = mean_scores
u_top10_succeeded['vina_std'] = std_scores
u_top10_succeeded['vina_range'] = u_top10_succeeded['vina_max'] - u_top10_succeeded['vina_min']


# 3. Judge geometric inclusion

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

for _, row in u_top10_succeeded.iterrows():

    host = row['Host']
    guest = row['Guest']

    sdf_host = f'../../../Data/CyD_3D/SDF_Host/{host}.sdf'
    pdbqt_guest = os.path.join(
        'Guest_3D_Out',
        f'{guest}',
        f'{host}_{guest}_out.pdbqt'
    )

    # --- geometric information of all binding modes ---
    ratio_dict = geometric_info(sdf_host=sdf_host, pdbqt_guest=pdbqt_guest)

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

# --- Save results ---
u_top10_succeeded['total_modes'] = total_modes
u_top10_succeeded['n_geometric_passed'] = n_geometric_passed
u_top10_succeeded['geometric_passed_ratio'] = geometric_passed_ratios
u_top10_succeeded['top1_ratio'] = top1_ratios
u_top10_succeeded['top3_ratio'] = top3_ratios
u_top10_succeeded['top5_ratio'] = top5_ratios


# 4. Judge inclusion finally

u_top10_succeeded['passed'] = (
    (u_top10_succeeded['top1_ratio'] == 1) &
    (u_top10_succeeded['top3_ratio'] >= 2/3) &
    (u_top10_succeeded['top5_ratio'] >= 3/5)
).astype(int)

output_dir = '06_Output'
os.makedirs(output_dir, exist_ok=True)

u_top10_succeeded.to_csv(
    os.path.join(output_dir, 'u_top10_succeeded_plus_dock_result.csv'),
    index=False
)


# 5. Check details

print('-' * 70)
print('[total]')
print(f'[total pairs]: {len(u_top10_succeeded)}')
print(f"[passed pairs]: {len(u_top10_succeeded[u_top10_succeeded['passed'] == 1])}")
print(f"[passed ratio]: {len(u_top10_succeeded[u_top10_succeeded['passed'] == 1]) / len(u_top10_succeeded)}")
print('-' * 70)

print('-' * 70)
for host in ['alpha-cyclodextrin', 'beta-cyclodextrin', 'gamma-cyclodextrin']:

    print(f'[{host}]')

    n_total = len(u_top10_succeeded[u_top10_succeeded['Host'] == host])
    n_passed = len(u_top10_succeeded[(u_top10_succeeded['Host'] == host) & (u_top10_succeeded['passed'] == 1)])
    passed_ratio = n_passed / n_total

    print(f'[total pairs]: {n_total}')
    print(f'[passed pairs]: {n_passed}')
    print(f'[passed ratio]: {passed_ratio}')

    print('-' * 70)
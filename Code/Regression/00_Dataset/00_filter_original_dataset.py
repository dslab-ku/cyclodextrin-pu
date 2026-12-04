import pandas as pd
import os

# --- Import my functions ---
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.getcwd(), "../../../")
)
sys.path.append(PROJECT_ROOT)

from Code.Utils.processing.element_filtering import element_filtering
from Code.Utils.processing.standardize_smiles import standardize_smiles


# 1. Read the native cyclodextrin dataframe & Add necessary columns to native_df

original_df = pd.read_csv('../../../Data/Positive/Original/CDEnrichedData.csv').drop(columns=['Unnamed: 0'])

host_list = [
    'alpha-cyclodextrin',
    'beta-cyclodextrin',
    'gamma-cyclodextrin'
]
native_df = pd.concat([original_df[original_df['Host'] == host] for host in host_list])

native_df = native_df[[
    'Host', 'Guest',
    'IsomericSMILES_Host', 'IsomericSMILES',
    'T', 'pH',
    'DeltaG', 'K', 'Reference'
]]

# --- Add standard & parent smiles columns to native_df ---
native_df['StandardSMILES'] = native_df['IsomericSMILES'].apply(standardize_smiles)
native_df['StandardSMILES_Host'] = native_df['IsomericSMILES_Host'].apply(standardize_smiles)
native_df['ParentSMILES'] = (
    native_df['StandardSMILES']
    .apply(lambda x: standardize_smiles(x, uncharge=True, stereochemistry=False))
)

# --- Drop IsomericSMILES_Host columns ---
native_df = native_df.drop(columns=['IsomericSMILES', 'IsomericSMILES_Host'])


# 2. Filter entries based on conditions (pH & T) & elements

# --- conditions(T, pH) ---
native_df = native_df[(native_df['T'] == 298.0) & (native_df['pH'] == 7.0)]

# --- elements ---
native_df = native_df[native_df['StandardSMILES'].apply(element_filtering)].reset_index(drop=True)


# 3. Drop duplicates of same ['Host', 'StandardSMILES'] pair

# --- Pick up rows having same ['Host', 'StandardSMILES'] pair ---
same_pairs = native_df[
    native_df.duplicated(subset=['Host', 'StandardSMILES'], keep=False)
].sort_values(by=['StandardSMILES']).reset_index(drop=True)

# --- Drop duplicates in same_pairs ---
same_pairs_mean = (
    same_pairs
    .groupby(['Host', 'StandardSMILES'], as_index=False)
    .agg({
        'Guest': 'first',
        'T': 'first',
        'pH': 'first',
        'DeltaG': 'mean',
        'StandardSMILES_Host': 'first',
        'ParentSMILES': 'first'
    })
)


# 4. Correct smiles mismatch etc. manually

# --- Split native_df into same_pairs & other ---
native_df = native_df.merge(
    same_pairs[['Host', 'StandardSMILES']],
    on=['Host', 'StandardSMILES'],
    how='left',
    indicator=True
)

native_df = native_df[
    native_df['_merge'] == 'left_only'
].drop(columns=['_merge']).reset_index(drop=True)

# --- pick up guests probably having some smiles ---
smiles_counts = (
    native_df
    .groupby('Guest')['ParentSMILES']
    .nunique()
)

multi_smiles_guests = smiles_counts[
    smiles_counts > 1
].index

multi_smiles_df = (
    native_df[
        native_df['Guest'].isin(multi_smiles_guests)
    ]
    .sort_values(by=['Guest'])
    .reset_index(drop=True)
)

# --- Correct suspicious rows manually ---

# 2-chlorocinnamic acid(Cc1ccccc1/C=C/C(=O)[O-]): smiles does not contain Cl
chlorocinnamic_smiles = standardize_smiles('O=C([O-])/C=C/c1ccccc1Cl')

native_df.loc[
    (
        (native_df['Guest'] == '2-chlorocinnamic acid') &
        (native_df['StandardSMILES'] == 'Cc1ccccc1/C=C/C(=O)[O-]')
    ),
    'StandardSMILES'
] = chlorocinnamic_smiles

# 3-methylbenzoic acid(COc1cccc(C(=O)[O-])c1): methyl -> methoxy
native_df = native_df[
    ~(
        (native_df['Guest'] == '3-methylbenzoic acid') &
        (native_df['StandardSMILES'] == 'COc1cccc(C(=O)[O-])c1')
    )
].reset_index(drop=True)

# doxorubicin(~ NCl ~): incorrect smiles
dx_smiles = 'COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1'

native_df = native_df[
    ~(
        (native_df['Guest'] == 'doxorubicin') &
        (native_df["StandardSMILES"] != dx_smiles)
    )
].reset_index(drop=True)

native_df.loc[
    (native_df['Guest'] == 'doxorubicin'),
    'DeltaG'
] = -16.12

# phenylalanylglycylglycine(N[C@@H](Cc1ccccc1)C(=O)[O-]): its smiles is phenylalanine
native_df = native_df[
    ~(
        (native_df['Guest'] == 'phenylalanylglycylglycine') &
        (native_df['StandardSMILES'] == 'N[C@@H](Cc1ccccc1)C(=O)[O-]')
    )
].reset_index(drop=True)

# muconic acid(O=C([O-])C=CC=CC(=O)[O-]): stereochemistry is unknown
# t,t-2,4-hexadiendioic acid

print()
print('[muconic acid smiles]')
print(
    native_df[
        native_df['Guest'] == 'muconic acid'
    ]
    [['StandardSMILES', 'ParentSMILES']]
)
print()

muconic_smiles = standardize_smiles('O=C([O-])/C=C/C=C/C(=O)[O-]')

native_df.loc[
    (
        (native_df['Guest'] == 'muconic acid') &
        (native_df['StandardSMILES'] == 'O=C([O-])C=CC=CC(=O)[O-]')
    ),
    'StandardSMILES'
] = muconic_smiles


# 5. Concatenate native_df & same_pairs_mean

native_df = native_df[
    ['Host', 'Guest', 'StandardSMILES', 'ParentSMILES', 'StandardSMILES_Host', 'DeltaG']
]

same_pairs_mean = same_pairs_mean[
    ['Host', 'Guest', 'StandardSMILES', 'ParentSMILES', 'StandardSMILES_Host', 'DeltaG']
]

filtered_native_df = (
    pd.concat(
        [native_df, same_pairs_mean],
        ignore_index=True
    )
    .sample(frac=1, random_state=42)
    .sort_values(by=['Host'])
    .reset_index(drop=True)
)


# 6. Save dataframes

output_dir = '00_Output'
os.makedirs(output_dir, exist_ok=True)

# --- from step 3 ---
same_pairs.to_csv(os.path.join(output_dir, 'same_pairs.csv'), index=False)

# --- from step 4 ---
multi_smiles_df.to_csv(os.path.join(output_dir, 'multi_smiles_df.csv'), index=False)

# --- from step 5 ---
filtered_native_df.to_csv(os.path.join(output_dir, 'filtered_native_df.csv'), index=False)


# 7. Check details of dataset

# --- Count number of unique guests ---
print()
print('unique guests')
print(f"unique StandardSMILES: {len(filtered_native_df['StandardSMILES'].unique())}")
print()
print(f"unique ParentSMILES: {len(filtered_native_df['ParentSMILES'].unique())}")
print()

# --- Count number of hosts for each guest ---
guest_host_counts = (
    filtered_native_df
    .groupby('StandardSMILES')['Host']
    .nunique()
)

guests_3hosts = guest_host_counts[guest_host_counts == 3]
guests_2hosts = guest_host_counts[guest_host_counts == 2]
guests_1host  = guest_host_counts[guest_host_counts == 1]

print()
print('Guest-Host')
print(f'Guests with 3 hosts: {len(guests_3hosts)}')
print(f'Guests with 2 hosts: {len(guests_2hosts)}')
print(f'Guests with 1 host : {len(guests_1host)}')
print()

# --- Check Host distribution ---
print()
print(filtered_native_df['Host'].value_counts())
print()
import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


# 1. Load P & U total train df

pu_total_train = pd.read_csv(
    os.path.join('01_Output', 'pu_total_train.gz'),
    compression='gzip'
)


# 2. Prepare propteries of guests in P & U total

# --- split pu_total into p_train & u_total_train ---
p_train = pu_total_train[pu_total_train['label'] == 1]
u_total_train = pu_total_train[pu_total_train['label'] == 0]

# --- matching descriptors ---
desc_functions = [
    ('MolWt', Descriptors.ExactMolWt), 
    ('MolLogP', Descriptors.MolLogP),
    ('TPSA', Descriptors.TPSA),
    ('HBA', Descriptors.NumHAcceptors),
    ('HBD', Descriptors.NumHDonors),
    ('RotatableBonds', Descriptors.NumRotatableBonds),
    ('Fsp3', Descriptors.FractionCSP3)
]

# --- Prepare p_props_df ---
p_compounds = p_train['StandardSMILES'].unique().tolist()

p_props = []
for smiles in p_compounds:
    mol = Chem.MolFromSmiles(smiles)

    row = {'StandardSMILES': smiles}

    for name, func in desc_functions:
        row[name] = func(mol)

    p_props.append(row)

p_props_df = pd.DataFrame(p_props)    

# --- Prepare u_props_df ---
u_compounds = u_total_train['StandardSMILES'].unique().tolist()

u_props = []
for smiles in u_compounds:
    mol = Chem.MolFromSmiles(smiles)

    row = {'StandardSMILES': smiles}

    for name, func in desc_functions:
        row[name] = func(mol)

    u_props.append(row)

u_props_df = pd.DataFrame(u_props)


# 3. Filter U compounds based on the chemical property distribution of P compounds

# --- scaling ---
X_p = p_props_df[
    [name for name, _ in desc_functions]
].values

scaler = StandardScaler()
X_p_scaled = scaler.fit_transform(X_p)

# --- One-Class SVM ---
ocsvm = OneClassSVM(
    kernel='rbf',
    gamma='scale',
    nu=0.3
)

ocsvm.fit(X_p_scaled)

# --- Predict outlier or not ---
X_u = u_props_df[
    [name for name, _ in desc_functions]
].values

X_u_scaled = scaler.transform(X_u)

pred = ocsvm.predict(X_u_scaled)

u_filtered = (
    u_props_df[pred == 1]
    .reset_index(drop=True)
)

u_removed = (
    u_props_df[pred == -1]
    .reset_index(drop=True)
)

print(f'U total    : {len(u_props_df):,}')
print(f'U filtered : {len(u_filtered):,}')
print(f'U removed  : {len(u_removed):,}')


# 4. Build P & U filtered df

filtered_compounds = u_filtered['StandardSMILES'].tolist()

u_filtered_train = u_total_train[
    u_total_train['StandardSMILES']
    .isin(filtered_compounds)
]

pu_filtered_train = pd.concat([p_train, u_filtered_train])

# --- save directory ---
output_dir = '03_Output'
os.makedirs(output_dir, exist_ok=True)

# --- save ---
pu_filtered_train.to_csv(os.path.join(output_dir, 'pu_filtered_train.gz'), compression='gzip', index=False)

p_props_df.to_csv(os.path.join(output_dir, 'p_props_df.gz'), compression='gzip', index=False)
u_props_df.to_csv(os.path.join(output_dir, 'u_props_df.gz'), compression='gzip', index=False)
u_filtered.to_csv(os.path.join(output_dir, 'u_filtered.gz'), compression='gzip', index=False)
u_removed.to_csv(os.path.join(output_dir, 'u_removed.gz'), compression='gzip', index=False)
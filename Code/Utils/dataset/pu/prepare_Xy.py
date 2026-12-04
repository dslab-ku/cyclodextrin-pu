import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator


def prepare_Xy(df, df_cols, fp_generator):

    X = []
    y = []
    classes = []
    groups = []
    feature_names = None

    for _, row in df.iterrows():

        smiles_host = row[df_cols['host']]
        smiles_guest = row[df_cols['guest']]

        l = row[df_cols['y']]
        cls = row[df_cols['class']]
        gp = row[df_cols['group']]

        # --- host features ---
        mol_host = Chem.MolFromSmiles(smiles_host)

        descs_host = {
            'MolWt_host': Descriptors.ExactMolWt(mol_host),
            'HBA_host': Descriptors.NumHAcceptors(mol_host),
            'HBD_host': Descriptors.NumHDonors(mol_host),
            'RotatableBondsBonds_host': Descriptors.NumRotatableBonds(mol_host)
        }

        # --- guest features ---
        mol_guest = Chem.MolFromSmiles(smiles_guest)

        fp_guest = fp_generator.GetFingerprintAsNumPy(mol_guest)

        descs_guest = {
            'MolWt_guest': Descriptors.ExactMolWt(mol_guest),
            'MolLogP_guest': Descriptors.MolLogP(mol_guest),
            'TPSA_guest': Descriptors.TPSA(mol_guest),
            'HBA_guest': Descriptors.NumHAcceptors(mol_guest),
            'HBD_guest': Descriptors.NumHDonors(mol_guest),
            'RotatableBonds_guest': Descriptors.NumRotatableBonds(mol_guest),
            'FractionCSP3_guest': Descriptors.FractionCSP3(mol_guest)
        }

        # --- host-guest features ---
        features = (
            list(descs_host.values()) +
            list(fp_guest) +
            list(descs_guest.values())
        )

        X.append(features)
        y.append(l)
        classes.append(cls)
        groups.append(gp)

        # --- feature names ---
        if feature_names is None:
            feature_names = (
                list(descs_host.keys()) +
                [f'FP_{i}_guest' for i in range(len(fp_guest))] +
                list(descs_guest.keys())
            )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    classes = np.asarray(classes)
    groups = np.asarray(groups)

    return X, y, classes, groups, feature_names
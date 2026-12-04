from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms, inchi
import os


# 1. Load SDF files

alpha = Chem.SDMolSupplier('./CIF_to_SDF/alpha-cyclodextrin.sdf', removeHs=False)[0]
beta = Chem.SDMolSupplier('./CIF_to_SDF/beta-cyclodextrin.sdf', removeHs=False)[0]
gamma = Chem.SDMolSupplier('./CIF_to_SDF/gamma-cyclodextrin.sdf', removeHs=False)[0]


# 2. Add Hs & Optimize molecules

alpha = Chem.AddHs(alpha, addCoords=True)
beta = Chem.AddHs(beta, addCoords=True)
gamma = Chem.AddHs(gamma, addCoords=True)

def optimize_hydrogens_only(mol, maxIts=500):

    props = AllChem.MMFFGetMoleculeProperties(mol)

    if props is None:
        raise ValueError('MMFF parameters could not be assigned.')

    ff = AllChem.MMFFGetMoleculeForceField(mol, props)

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            ff.AddFixedPoint(atom.GetIdx())

    ff.Initialize()
    ff.Minimize(maxIts=maxIts)

    return mol

alpha = optimize_hydrogens_only(alpha)
beta = optimize_hydrogens_only(beta)
gamma = optimize_hydrogens_only(gamma)


# 3. Canonicalize the cconformation

rdMolTransforms.CanonicalizeMol(alpha, normalizeCovar=False, ignoreHs=True)
rdMolTransforms.CanonicalizeMol(beta, normalizeCovar=False, ignoreHs=True)
rdMolTransforms.CanonicalizeMol(gamma, normalizeCovar=False, ignoreHs=True)


# 4. Save SDF files

output_dir = 'SDF_Hopt'
os.makedirs(output_dir, exist_ok=True)

with Chem.SDWriter(os.path.join(output_dir, 'alpha-cyclodextrin_Hopt.sdf')) as w:
    w.write(alpha)

with Chem.SDWriter(os.path.join(output_dir, 'beta-cyclodextrin_Hopt.sdf')) as w:
    w.write(beta)

with Chem.SDWriter(os.path.join(output_dir, 'gamma-cyclodextrin_Hopt.sdf')) as w:
    w.write(gamma)


# 5. Check inchikey

def compare_inchikey(name, mol_ob, mol_hopt):

    key_ob = inchi.MolToInchiKey(mol_ob)
    key_hopt = inchi.MolToInchiKey(mol_hopt)

    print(f'[{name}]')
    print(f'OB   : {key_ob}')
    print(f'Hopt : {key_hopt}')

    if key_ob == key_hopt:
        print('InChIKey identical (connectivity + stereochemistry match)')
    else:
        print('InChIKey differs')

        ob_parts = key_ob.split('-')
        h_parts = key_hopt.split('-')

        if ob_parts[0] == h_parts[0]:
            print('  Connectivity: identical')
        else:
            print('  Connectivity: different')

        if len(ob_parts) > 1 and len(h_parts) > 1:
            if ob_parts[1] == h_parts[1]:
                print('  Stereochemistry: identical')
            else:
                print('  Stereochemistry: different')

    print()

alpha_ob = Chem.SDMolSupplier('./SDF_OB/alpha-cyclodextrin_ob.sdf', removeHs=False)[0]
beta_ob = Chem.SDMolSupplier('./SDF_OB/beta-cyclodextrin_ob.sdf', removeHs=False)[0]
gamma_ob = Chem.SDMolSupplier('./SDF_OB/gamma-cyclodextrin_ob.sdf', removeHs=False)[0]

compare_inchikey('alpha', alpha_ob, alpha)
compare_inchikey('beta', beta_ob, beta)
compare_inchikey('gamma', gamma_ob, gamma)

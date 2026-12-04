from rdkit import Chem


def element_filtering(
        smiles,
        allowed = {
            1, 6, 7, 8, # H, C, N, O
            15, 16, # P, S
            9, 17, 35, 53 # F, Cl, Br, I
        }
):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    
    if any(atom.GetAtomicNum() not in allowed for atom in mol.GetAtoms()):
        return False
    
    return True
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

# --- initialize ---
normalizer = rdMolStandardize.Normalizer()
uncharger = rdMolStandardize.Uncharger()

def standardize_smiles(
        smiles,
        normalize=True, canonical=True,
        uncharge=False, stereochemistry=True
):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    try:
        if normalize:
            mol = normalizer.normalize(mol)
        
        if uncharge:
            mol = uncharger.uncharge(mol)
        
        return Chem.MolToSmiles(mol, canonical=canonical, isomericSmiles=stereochemistry)
    
    except Exception:
        return None
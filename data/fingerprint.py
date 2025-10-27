from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import numpy as np


def smiles_to_ecfp(smi: str, radius=2, n_bits=2048) -> np.ndarray:
    """Convert one SMILES to binary ECFP numpy array (or return None if invalid)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


if __name__ == "__main__":
    smi = "CCO"
    ecfp = smiles_to_ecfp(smi)
    print(f"SMILES: {smi}")
    print(f"ECFP: {ecfp}")
    print(f"ECFP length: {len(ecfp)}")

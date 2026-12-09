"""Make a labeled molecular fixture solely for mechanical decoder testing."""

from common import HERE, configure

configure()
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

FIXTURES = {
    "smoke_aromatic_a": "CC(=O)c1ccccc1",
    "smoke_aromatic_b": "CCOC(=O)c1ccc(O)cc1",
}


def main():
    generator = GetMorganGenerator(radius=2, fpSize=4096)
    bits, formula = [], []
    for smiles in FIXTURES.values():
        mol = Chem.MolFromSmiles(smiles)
        fp = generator.GetFingerprintAsNumPy(mol)
        bits.append(np.where(fp, 0.93, 0.025).astype(np.float32))
        formula.append(CalcMolFormula(mol))
    path = HERE / "smoke_input.npz"
    np.savez_compressed(path, molecule_id=np.array(list(FIXTURES)), formula=np.array(formula),
                        probabilities=np.stack(bits))
    print(path, flush=True)


if __name__ == "__main__":
    main()

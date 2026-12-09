from rdkit import Chem


def key14(m):
    """Plain InChIKey14 without stereo (train.parquet inchikey14 convention)."""
    m = Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None

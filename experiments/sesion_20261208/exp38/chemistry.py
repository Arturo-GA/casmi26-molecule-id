"""Decompose observed ester bonds into an anchored oxygen piece and an acyl piece."""

from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import Descriptors


ESTER = Chem.MolFromSmarts('[C;X3:1](=[O;X1:2])-[O;X2;H0:3]-[#6:4]')
ZIP = Chem.MolzipParams()
ZIP.label = Chem.MolzipLabel.Isotope


def clean(smiles):
    if '.' in smiles or 'O' not in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
                          for a in mol.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def split(mol):
    for carbon, carbonyl_o, oxygen, anchor in mol.GetSubstructMatches(ESTER):
        bond = mol.GetBondBetweenAtoms(carbon, oxygen)
        if bond.IsInRing():
            continue
        acid_aryl = any(a.GetIsAromatic() for a in mol.GetAtomWithIdx(carbon).GetNeighbors()
                        if a.GetIdx() not in (oxygen, carbonyl_o))
        phenolic = mol.GetAtomWithIdx(anchor).GetIsAromatic()
        if phenolic and not acid_aryl:
            continue
        if not phenolic and mol.GetRingInfo().NumRings() < 2:
            continue
        parts_indices = []
        broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(1, 1)])
        pieces = Chem.GetMolFrags(broken, asMols=True, fragsMolAtomMapping=parts_indices)
        if len(pieces) != 2:
            continue
        left = next(i for i, piece in enumerate(parts_indices) if oxygen in piece)
        core, acyl = pieces[left], pieces[1-left]
        if not 2 <= acyl.GetNumHeavyAtoms() <= 14:
            continue
        if phenolic:
            domain = 'depside'
        else:
            n_carbon = sum(a.GetAtomicNum() == 6 for a in core.GetAtoms())
            ring_atoms = core.GetRingInfo().AtomRings()
            n_nonaromatic_rings = sum(any(not core.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
                                      for ring in ring_atoms)
            if n_carbon < 10 or n_nonaromatic_rings < 2:
                continue
            domain = 'polycycle'
        yield domain, Chem.MolToSmiles(core), Chem.MolToSmiles(acyl), Descriptors.ExactMolWt(core), Descriptors.ExactMolWt(acyl)


@lru_cache(maxsize=50000)
def parsed_piece(smiles):
    return Chem.MolFromSmiles(smiles)


def join(core, acyl):
    mol = Chem.molzip(parsed_piece(core), parsed_piece(acyl), ZIP)
    Chem.SanitizeMol(mol)
    return mol


def smoke():
    cases = ('CC(=O)OC1CCC2CCCCC2C1', 'Cc1cc(O)c(OC(=O)c2cc(O)ccc2O)cc1C')
    expected = ('polycycle', 'depside')
    for smiles, name in zip(cases, expected, strict=True):
        mol = clean(smiles)
        [(domain, core, acyl, a, b)] = list(split(mol))
        product = join(core, acyl)
        assert domain == name
        assert abs(a + b - Descriptors.ExactMolWt(mol)) < 1e-7
        assert Chem.MolToSmiles(product) == Chem.MolToSmiles(mol)
    assert not list(split(clean('CCCC1CCOC1=O')))

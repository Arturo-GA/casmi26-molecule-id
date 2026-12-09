"""Restrained condensation templates and link-retaining fragment masses."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors


H = 1.00782503223
PROTON = 1.00727646662
WATER = 18.010564684
ELECTRON = 0.000548579909
PERIODIC_TABLE = Chem.GetPeriodicTable()
ISOTOPE = {
    PERIODIC_TABLE.GetElementSymbol(z): PERIODIC_TABLE.GetMostCommonIsotopeMass(z)
    for z in range(1, 119)
}
FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)([0-9]*)")
ACID = Chem.MolFromSmarts("[CX3](=[OX1])-[OX2H1]")
ALCOHOL = Chem.MolFromSmarts("[OX2H1]-[#6;!$([CX3]=[!#6])]")
PRIMARY_AMINE = Chem.MolFromSmarts("[NX3H2;+0]-[CX4]")
HEMIACETAL = Chem.MolFromSmarts("[CX4;R]([OX2;R])-[OX2H1;!R]")

BLOCK_SMILES = {
    "glycoside": {
        "glucose": "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
        "galactose": "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O",
        "mannose": "OC[C@H]1O[C@@H](O)[C@@H](O)[C@@H](O)[C@@H]1O",
        "xylose-control": "O[C@H]1OC[C@@H](O)[C@H](O)[C@H]1O",
        "fucose-control": "C[C@@H]1O[C@H](O)[C@@H](O)[C@H](O)[C@H]1O",
        "glucuronate-control": "O=C(O)[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    },
    "amide": {
        "glycine": "NCC(=O)O", "alanine": "C[C@@H](N)C(=O)O",
        "valine": "CC(C)[C@@H](N)C(=O)O", "leucine": "CC(C)C[C@@H](N)C(=O)O",
        "isoleucine": "CC[C@H](C)[C@@H](N)C(=O)O", "serine": "N[C@@H](CO)C(=O)O",
        "threonine": "C[C@@H](O)[C@H](N)C(=O)O", "cysteine": "N[C@@H](CS)C(=O)O",
        "methionine": "CSCC[C@@H](N)C(=O)O", "aspartate": "N[C@@H](CC(=O)O)C(=O)O",
        "glutamate": "N[C@@H](CCC(=O)O)C(=O)O",
        "asparagine": "N[C@@H](CC(N)=O)C(=O)O", "glutamine": "N[C@@H](CCC(N)=O)C(=O)O",
        "lysine": "NCCCC[C@@H](N)C(=O)O", "ornithine": "NCCC[C@@H](N)C(=O)O",
        "arginine": "NC(=N)NCCC[C@@H](N)C(=O)O", "histidine": "N[C@@H](Cc1cnc[nH]1)C(=O)O",
        "phenylalanine": "N[C@@H](Cc1ccccc1)C(=O)O",
        "tyrosine": "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
        "tryptophan": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
        "citrulline": "NC(=O)NCCC[C@@H](N)C(=O)O",
        "beta-alanine": "NCCC(=O)O", "GABA": "NCCCC(=O)O", "taurine": "NCCS(=O)(=O)O",
    },
    "ester": {
        "glycerol": "OCC(O)CO", "lactate": "C[C@@H](O)C(=O)O",
        "malate": "O=C(O)C[C@@H](O)C(=O)O",
        "quinate": "O=C(O)[C@]1(O)C[C@@H](O)[C@@H](O)[C@H](O)C1",
        "shikimate": "O=C(O)C1=C[C@@H](O)[C@@H](O)[C@H](O)C1",
        "dimethylethanolamine": "CN(C)CCO",
        "hydroxytyrosol": "OCCc1ccc(O)c(O)c1", "tyrosol": "OCCc1ccc(O)cc1",
        "benzyl-alcohol": "OCc1ccccc1", "phenethyl-alcohol": "OCCc1ccccc1",
        "sorbitol": "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
        "myo-inositol": "O[C@H]1[C@@H](O)[C@H](O)[C@H](O)[C@@H](O)[C@H]1O",
    },
}


@dataclass(frozen=True)
class Block:
    family: str
    name: str
    mol: Chem.Mol
    key: str
    smiles: str
    mass: float


def blocks():
    result = []
    for family, structures in BLOCK_SMILES.items():
        for name, smiles in structures.items():
            mol = Chem.MolFromSmiles(smiles)
            result.append(Block(family, name, mol, Chem.MolToInchiKey(mol)[:14],
                                Chem.MolToSmiles(mol), Descriptors.ExactMolWt(mol)))
    return result


@lru_cache(maxsize=300_000)
def formula_mass(formula):
    if not formula:
        return None
    tokens = FORMULA_TOKEN.findall(formula)
    if "".join(symbol + count for symbol, count in tokens) != formula:
        return None
    try:
        return sum(ISOTOPE[symbol] * int(count or 1) for symbol, count in tokens)
    except KeyError:
        return None


@lru_cache(maxsize=4096)
def read_parent(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
        return None
    return mol


def make_product(a, b, left, right, remove, nucleophile):
    editable = Chem.RWMol(Chem.CombineMols(a, b))
    atom = editable.GetAtomWithIdx(nucleophile)
    if atom.GetNumExplicitHs():
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
    editable.AddBond(left, right, Chem.BondType.SINGLE)
    editable.RemoveAtom(remove)
    product = editable.GetMol()
    try:
        Chem.SanitizeMol(product)
    except ValueError:
        return None
    return product, left - (remove < left), right - (remove < right)


def products(a, b):
    offset = a.GetNumAtoms()
    if b.family == "glycoside":
        options = ((left, offset + carbon, offset + oxygen, left)
                   for left, _ in a.GetSubstructMatches(ALCOHOL)
                   for carbon, _, oxygen in b.mol.GetSubstructMatches(HEMIACETAL))
    else:
        nucleophile = PRIMARY_AMINE if b.family == "amide" else ALCOHOL
        options = ((carbon, offset + site, oxygen, offset + site)
                   for carbon, _, oxygen in a.GetSubstructMatches(ACID)
                   for site, _ in b.mol.GetSubstructMatches(nucleophile))
    seen = set()
    for left, right, remove, site in options:
        generated = make_product(a, b.mol, left, right, remove, site)
        if generated is None:
            continue
        product, pa, pb = generated
        stereo_variants = [product]
        if b.family == "glycoside" and product.GetAtomWithIdx(pb).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            anomer = Chem.Mol(product)
            anomer.GetAtomWithIdx(pb).InvertChirality()
            stereo_variants.append(anomer)
        for variant in stereo_variants:
            smiles = Chem.MolToSmiles(variant)
            if smiles not in seen:
                seen.add(smiles)
                yield smiles, variant, (pa, pb)


def component_fragments(mol, linkage=None):
    """Masses of proper connected pieces after removal of up to two bonds."""
    adjacency = [[] for _ in mol.GetAtoms()]
    masses = []
    bonds = []
    for atom in mol.GetAtoms():
        isotope = atom.GetIsotope()
        neutral = (PERIODIC_TABLE.GetMassForIsotope(atom.GetAtomicNum(), isotope)
                   if isotope else ISOTOPE[atom.GetSymbol()])
        masses.append(neutral + atom.GetTotalNumHs() * H)
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        index = len(bonds)
        bonds.append((left, right))
        adjacency[left].append((right, index))
        adjacency[right].append((left, index))
    joined = next((i for i, bond in enumerate(bonds) if set(bond) == set(linkage)), None) if linkage else None
    cuttable = [i for i in range(len(bonds)) if i != joined]
    required = sum(1 << i for i in linkage) if linkage else 0
    whole = (1 << len(masses)) - 1
    pieces = set()
    for count in (1, 2):
        for removed in combinations(cuttable, count):
            pending = whole
            while pending:
                root = linkage[0] if linkage else (pending & -pending).bit_length() - 1
                stack = [root]
                pending &= ~(1 << root)
                component = 1 << root
                while stack:
                    at = stack.pop()
                    for other, bond in adjacency[at]:
                        bit = 1 << other
                        if pending & bit and bond not in removed:
                            component |= bit
                            pending &= ~bit
                            stack.append(other)
                if component != whole and component & required == required:
                    pieces.add(component)
                if linkage:
                    break
    return np.unique([round(sum(mass for i, mass in enumerate(masses) if piece & (1 << i)), 8)
                      for piece in pieces])

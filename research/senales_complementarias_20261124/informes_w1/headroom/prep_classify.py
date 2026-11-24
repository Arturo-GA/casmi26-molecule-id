"""Classifier copied from prep.py (heuristic SMARTS classes) + NP-likeness score."""
import collections
import os
import sys
from rdkit import Chem, RDConfig
from rdkit.Chem import rdMolDescriptors
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer
NPM = npscorer.readNPModel()


def npscore(m):
    try:
        return npscorer.scoreMol(m, NPM)
    except Exception:
        return float('nan')


# ---------------- SMARTS classes (cheap, heuristic) ----------------
S = {k: Chem.MolFromSmarts(v) for k, v in {
    'pyranose': '[#6;R1]1(-[#8])[#6;R1](-[#8])[#6;R1](-[#8])[#6;R1][#8;R1][#6;R1]1',
    'furanose': '[#6;R1]1(-[#8])[#6;R1](-[#8])[#6;R1][#8;R1][#6;R1]1',
    'flav2': 'c1ccccc1-[#6;R]1~[#6;R]~[#6;R]~c2ccccc2~[#8;R]1',
    'flav3': 'c1ccccc1-[#6;R]1~[#6;R]~[#8;R]~c2ccccc2~[#6;R]1',
    'chalcone': 'c1ccccc1-[CX3](=O)-[#6]~[#6]-c1ccccc1',
    'coumarin': '[#8]=[#6]1~[#6]~[#6]~c2ccccc2~[#8]1',
    'steroid': '[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2',
    'aa_backbone': '[NX3][CX4][CX3](=O)[NX3,OX2]',
    'amide': '[NX3][CX3](=O)[#6]',
    'basic_N': '[NX3;!$(N-[#6]=[O,S,N]);!$(N-[S,P]=O);!$(N-a);!$(N#*);!$(N=*);!$([N]-[N]);!$(N-O)]',
    'arom_n': '[n]',
    'ring_N': '[#7;R]',
    'fatty_chain': '[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]',
    'cinnamoyl': 'c1ccccc1[CH]=[CH]C(=O)[O,N]',
    'phenol': 'c[OX2H]',
    'methyl_q': '[CH3][CX4;H0,H1]',
    'carboxylic': 'C(=O)[OX2H1]',
    'quinone': '[#6X3]1(=O)[#6X3]=,:[#6X3][#6X3](=O)[#6X3]=,:[#6X3]1',
    'indole': 'c1ccc2[nH]ccc2c1',
    'purine_like': 'c1ncc2nc[nH]c2n1',
    'nucleoside': '[#7;R]-[#6;R1]1[#8;R1][#6;R1][#6;R1][#6;R1]1',
}.items()}


def classify(m):
    """Return (primary class, flags dict). Heuristic, first-match priority."""
    if m is None:
        return 'unparsed', {}
    f = {k: len(m.GetSubstructMatches(p)) for k, p in S.items()}
    atoms = collections.Counter(a.GetSymbol() for a in m.GetAtoms())
    nC, nN, nO = atoms.get('C', 0), atoms.get('N', 0), atoms.get('O', 0)
    hal = sum(atoms.get(x, 0) for x in ('F', 'Cl', 'Br', 'I'))
    sugars = f['pyranose'] + f['furanose']
    arom_rings = rdMolDescriptors.CalcNumAromaticRings(m)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(m)
    flags = dict(sugar=sugars > 0, flavonoid=(f['flav2'] + f['flav3'] + f['chalcone']) > 0, coumarin=f['coumarin'] > 0,
                 steroid=f['steroid'] > 0, peptide=f['aa_backbone'] >= 2, fatty=f['fatty_chain'] > 0,
                 alkaloid=(nN > 0 and (f['basic_N'] > 0 or f['arom_n'] > 0) and f['ring_N'] > 0 and f['aa_backbone'] < 2),
                 terpenoid=(nN == 0 and hal == 0 and nC >= 10 and fsp3 >= 0.5 and arom_rings <= 1 and f['methyl_q'] >= 2 and f['fatty_chain'] == 0),
                 halogen=hal > 0, phenylpropanoid=f['cinnamoyl'] > 0, polyphenol=f['phenol'] >= 2, nucleoside=f['nucleoside'] > 0)
    if flags['peptide']:
        c = 'peptide'
    elif flags['nucleoside']:
        c = 'nucleoside'
    elif flags['flavonoid']:
        c = 'flavonoid'
    elif flags['steroid']:
        c = 'steroid'
    elif flags['coumarin']:
        c = 'coumarin'
    elif flags['alkaloid']:
        c = 'N-heterocycle/alkaloid'
    elif flags['terpenoid']:
        c = 'terpenoid-like'
    elif flags['fatty']:
        c = 'fatty/lipid'
    elif flags['phenylpropanoid'] or flags['polyphenol']:
        c = 'phenylpropanoid/polyphenol'
    elif nN > 0:
        c = 'other N'
    else:
        c = 'other CHO(S)'
    if flags['sugar'] and c not in ('nucleoside',):
        flags['glycoside'] = True
    else:
        flags['glycoside'] = False
    return c, flags

# Fenoles/alcoholes usados en esteres de acidos biliares del catalogo (train): separa la parte acida y la parte alcoholica
import sys, collections
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
side_ester = Chem.MolFromSmarts('[CH3][CH1]([CH2][CH2][C:1](=O)[O:2][#6:3])[CH1]1[CH2][CH2][CH1]2[CH1]3**[CH1,C]4**[CH2][CH2][C]4([CH3])[CH1]3**[C]12[CH3]')
side_amide = Chem.MolFromSmarts('[CH3][CH1]([CH2][CH2][C:1](=O)[N:2])[CH1]1[CH2][CH2][CH1]2[CH1]3**[CH1,C]4**[CH2][CH2][C]4([CH3])[CH1]3**[C]12[CH3]')
df = ct._catalog_df()
tr = df[(df.source & 1) > 0]
alc = collections.Counter(); amin = collections.Counter(); exa = {}
for s in tr.smiles:
    if 'C(=O)' not in s: continue
    mol = Chem.MolFromSmiles(s)
    if mol is None: continue
    for patt, cnt, kind in ((side_ester, alc, 'E'), (side_amide, amin, 'A')):
        for m in mol.GetSubstructMatches(patt):
            # atom indices of map 1 (carbonyl C) and map 2 (O/N)
            c = [m[i] for i, a in enumerate(patt.GetAtoms()) if a.GetAtomMapNum() == 1][0]
            x = [m[i] for i, a in enumerate(patt.GetAtoms()) if a.GetAtomMapNum() == 2][0]
            b = mol.GetBondBetweenAtoms(c, x).GetIdx()
            frag = Chem.FragmentOnBonds(mol, [b], addDummies=True)
            parts = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
            for p in parts:
                if any(at.GetIdx() for at in p.GetAtoms()) and p.GetNumAtoms() < 40:
                    smi = Chem.MolToSmiles(p)
                    if 'C12' in smi or p.GetNumAtoms() > 28: continue
                    smi = smi.replace('[*]', '*')
                    cnt[smi] += 1; exa.setdefault((kind, smi), s)
print('ALCOHOLES/FENOLES', len(alc))
for k, v in alc.most_common(150): print(v, k)
print('AMINAS', len(amin))
for k, v in amin.most_common(400): print(v, k)

import pandas as pd, collections
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('train_steroids.csv')
df = df[df.amineN]
# identify ring carbon bearing exocyclic N (amine); cut that bond; report N-substituent fragment and the core (with position)
core_q = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
amines = collections.Counter(); cores = collections.Counter(); combos = []
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    match = m.GetSubstructMatch(core_q)
    if not match: continue
    ring = set(match)
    for b in m.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        for x, y in ((a1, a2), (a2, a1)):
            if x.GetIdx() in ring and y.GetSymbol() == 'N' and not y.IsInRing() or (x.GetIdx() in ring and y.GetSymbol()=='N' and y.GetIdx() not in ring):
                # check amine (not amide)
                if any(nb.GetSymbol()=='C' and any(bb.GetBondTypeAsDouble()==2 and bb.GetOtherAtom(nb).GetSymbol()=='O' for bb in nb.GetBonds()) for nb in y.GetNeighbors()):
                    pass
                em = Chem.RWMol(m)
                em.RemoveBond(x.GetIdx(), y.GetIdx())
                frags = Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=False)
                fs = []
                for f in frags:
                    try:
                        Chem.SanitizeMol(f)
                    except Exception:
                        pass
                    fs.append(f)
                # amine fragment = one containing N y (smaller)
                fs = sorted(fs, key=lambda f: f.GetNumAtoms())
                am = Chem.MolToSmiles(fs[0]); co = Chem.MolToSmiles(fs[-1])
                pos = match.index(x.GetIdx())
                amines[am] += 1; cores[(co, pos)] += 1
                combos.append((am, co, pos, r.formula))
print('n compounds', len(df))
print('AMINES (as fragment after cutting C-N):')
for k, v in amines.most_common(80): print(v, k)
print('CORES (fragment, core-atom-index of attachment):')
for k, v in cores.most_common(40): print(v, k)

import pandas as pd, collections
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
df = pd.read_csv('ba_identities.csv')
patt = Chem.MolFromSmarts('[CH](C)CC[CX3](=O)[NX3]')
cnt = collections.Counter(); ex = {}
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    hits = m.GetSubstructMatches(patt)
    for h in hits:
        c24, n = h[4], h[6]
        b = m.GetBondBetweenAtoms(c24, n)
        fm = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
        frags = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False)
        for f in frags:
            if any(a.GetSymbol() == 'N' for a in f.GetAtoms()) and f.GetNumAtoms() < 30:
                try:
                    Chem.SanitizeMol(f)
                    s = Chem.MolToSmiles(f); fo = D.CalcMolFormula(f)
                except Exception:
                    continue
                cnt[(fo, s)] += 1; ex[(fo, s)] = r.smiles
for (fo, s), c in sorted(cnt.items(), key=lambda kv: kv[0][0]):
    print(c, fo, s)

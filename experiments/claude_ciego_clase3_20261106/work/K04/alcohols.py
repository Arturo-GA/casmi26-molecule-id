import pandas as pd, collections
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
df = pd.read_csv('ba_identities.csv')
patt = Chem.MolFromSmarts('[CH](C)CC[CX3](=O)[OX2][#6]')
cnt = collections.Counter()
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    for h in m.GetSubstructMatches(patt):
        c24, o = h[4], h[6]
        b = m.GetBondBetweenAtoms(c24, o)
        fm = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
        for f in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
            if f.GetNumAtoms() < 30 and not f.HasSubstructMatch(Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')):
                try:
                    Chem.SanitizeMol(f); cnt[(D.CalcMolFormula(f), Chem.MolToSmiles(f))] += 1
                except Exception: pass
print(len(cnt))
for (fo, s), c in sorted(cnt.items()):
    print(c, fo, s)

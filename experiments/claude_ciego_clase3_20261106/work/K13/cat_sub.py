# Busca subestructuras en el catalogo local (funcion de casetools); patrones SMARTS por argumento
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
pats = {a: Chem.MolFromSmarts(a) for a in sys.argv[1:]}
df = ct._catalog_df()
print('catalogo', len(df))
# prefiltro por texto para velocidad
hits = {a: [] for a in pats}
for s, src, m in zip(df.smiles, df.source, df.mass):
    if 'N' not in s and 'O' not in s:
        continue
    mol = None
    for a, p in pats.items():
        if mol is None:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                break
        if mol.HasSubstructMatch(p):
            hits[a].append((m, src, s))
for a, h in hits.items():
    print('PATRON', a, len(h))
    for m, src, s in sorted(h)[:60]:
        print(f'  {m:.4f} src{src} {D.CalcMolFormula(Chem.MolFromSmiles(s))} {s}')

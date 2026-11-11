# Usa la funcion de catalogo de casetools con una masa neutra alternativa (hipotesis [M+H]+)
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
m = float(sys.argv[1]); ppm = float(sys.argv[2])
df = ct._catalog_df()
w = df[(df.mass - m).abs() <= m * ppm * 1e-6].copy()
w['formula'] = [D.CalcMolFormula(Chem.MolFromSmiles(s)) for s in w.smiles]
w = w.drop_duplicates('key')
print(len(w), 'identidades en', ppm, 'ppm de', m)
print(w.formula.value_counts().head(20).to_string())
for r in w.itertuples():
    print(r.formula, r.source, r.key, r.smiles)

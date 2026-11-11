# Busqueda de subestructuras especificas (acilurea de EDC, formiatos en esteroides, DMAPA amidas) en el catalogo local
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
P = {
 'edc_acylurea': '[CH3][CH2]!@[NX3]!@C(=O)!@[NX3]!@[CH2]!@[CH2]!@[CH2]!@N([CH3])[CH3]',
 'dmapa_amide': 'C(=O)!@[NH]!@[CH2]!@[CH2]!@[CH2]!@N([CH3])[CH3]',
 'steroid_formate': '[CH1](=O)O[CH1]1CC[C]2([CH3])[CH1]CC[CH1]C2C1',
 'formate_big': '[CH1](=O)O[CX4]',
}
pats = {k: Chem.MolFromSmarts(v) for k, v in P.items()}
df = ct._catalog_df()
hits = {k: [] for k in P}
for s, src, m in zip(df.smiles, df.source, df.mass):
    if m < 300 or 'N' not in s and 'OC=O' not in s and 'O=CO' not in s:
        continue
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    for k, p in pats.items():
        if k == 'formate_big' and m < 450:
            continue
        if mol.HasSubstructMatch(p):
            hits[k].append((m, src, s))
for k, h in hits.items():
    print('PATRON', k, len(h))
    for m, src, s in sorted(h)[:80]:
        print(f'  {m:.4f} src{src} {D.CalcMolFormula(Chem.MolFromSmiles(s))} {s}')

# Esteres de acidos biliares con fenoles/BPA y amidas N,N-dimetil / N-etil en el catalogo
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
side = '[CH3][CH1]([CH2][CH2]C(=O)%s)[CH1]1[CH2][CH2][CH1]2[CH1]3**[CH1,C]4**[CH2][CH2][C]4([CH3])[CH1]3**[C]12[CH3]'
pats = {
 'BA_BPA_ester': Chem.MolFromSmarts(side % 'Oc1ccc(cc1)C(C)(C)c1ccccc1'),
 'BA_aryl_ester': Chem.MolFromSmarts(side % 'Oc1ccccc1'),
 'BA_NMe2': Chem.MolFromSmarts(side % 'N([CH3])[CH3]'),
 'BA_NHEt': Chem.MolFromSmarts(side % '[NH][CH2][CH3]'),
 'BA_any_amide': Chem.MolFromSmarts(side % 'N'),
 'BA_any_ester': Chem.MolFromSmarts(side % 'O[#6]'),
}
df = ct._catalog_df()
hits = {a: [] for a in pats}
for s, src, m in zip(df.smiles, df.source, df.mass):
    if 'C(=O)' not in s:
        continue
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    for a, p in pats.items():
        if mol.HasSubstructMatch(p):
            hits[a].append((m, src, s))
for a, h in hits.items():
    print('PATRON', a, len(h), 'train', sum(1 for x in h if x[1] & 1))
    lim = 60 if a in ('BA_BPA_ester','BA_aryl_ester','BA_NMe2','BA_NHEt') else 0
    for m, src, s in sorted(h)[:lim]:
        print(f'  {m:.4f} src{src} {D.CalcMolFormula(Chem.MolFromSmiles(s))} {s}')

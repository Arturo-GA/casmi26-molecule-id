# Busqueda estricta de aducto EDC (N-acilurea / O-acilisourea) y formiatos en nucleo esteroide
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
pats = {
 'acylurea_iso1': Chem.MolFromSmarts('[CX3](=O)N([CH2][CH3])C(=O)[NH][CH2][CH2][CH2]N([CH3])[CH3]'),
 'acylurea_iso2': Chem.MolFromSmarts('[CX3](=O)N([CH2][CH2][CH2]N([CH3])[CH3])C(=O)[NH][CH2][CH3]'),
 'isourea': Chem.MolFromSmarts('[CX3](=O)O[CX3](~N[CH2][CH3])~N[CH2][CH2][CH2]N([CH3])[CH3]'),
 'urea_DMAPA_Et': Chem.MolFromSmarts('[CH3][CH2]NC(=O)N[CH2][CH2][CH2]N([CH3])[CH3]'),
 'cholane_amide_NEt': Chem.MolFromSmarts('[CH3][CH1]([CH2][CH2]C(=O)N[CH2][CH3])[CH1]1[CH2][CH2][CH1]2[CH1]3[CH2,CH1][CH2,CH1][CH1]4[CH2][CH1,CH2][CH2][CH2][C]4([CH3])[CH1]3[CH2][CH2,CH1][C]12[CH3]'),
 'steroid_formate': Chem.MolFromSmarts('[CH1](=O)O[CH1;R]'),
}
core = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
df = ct._catalog_df()
hits = {a: [] for a in pats}
for s, src, m in zip(df.smiles, df.source, df.mass):
    if 'N' not in s and 'C=O' not in s and 'O=C' not in s:
        continue
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    for a, p in pats.items():
        if mol.HasSubstructMatch(p):
            if a == 'steroid_formate' and not mol.HasSubstructMatch(core):
                continue
            hits[a].append((m, src, s))
for a, h in hits.items():
    print('PATRON', a, len(h))
    for m, src, s in sorted(h)[:40]:
        print(f'  {m:.4f} src{src} {D.CalcMolFormula(Chem.MolFromSmiles(s))} {s}')

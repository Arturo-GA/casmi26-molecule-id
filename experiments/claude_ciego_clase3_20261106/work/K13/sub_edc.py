# Busca en el catalogo local motivos EDC / DMAPA / formiato sobre nucleo colanico
import sys
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
pats = {
 'acylurea_DMAPA': Chem.MolFromSmarts('C(=O)N(C)C(=O)NCCCN(C)C'),
 'urea_DMAPA': Chem.MolFromSmarts('NC(=O)NCCCN(C)C'),
 'carbamate_DMAPA': Chem.MolFromSmarts('OC(=O)NCCCN(C)C'),
 'amide_DMAPA': Chem.MolFromSmarts('[CX3](=O)NCCC[NX3]([CH3])[CH3]'),
 'NEt_acylurea': Chem.MolFromSmarts('C(=O)N(CC)C(=O)N'),
 'formate_ester': Chem.MolFromSmarts('[CH1](=O)O[CX4]'),
}
core = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
df = ct._catalog_df()
print('catalogo', len(df))
hits = {a: [] for a in pats}
for s, src, m in zip(df.smiles, df.source, df.mass):
    if 'N' not in s and 'C=O' not in s and 'O=C' not in s:
        continue
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    for a, p in pats.items():
        if mol.HasSubstructMatch(p):
            if a == 'formate_ester' and not mol.HasSubstructMatch(core):
                continue
            hits[a].append((m, src, s))
for a, h in hits.items():
    print('PATRON', a, len(h))
    for m, src, s in sorted(h)[:40]:
        print(f'  {m:.4f} src{src} {D.CalcMolFormula(Chem.MolFromSmiles(s))} {s}')

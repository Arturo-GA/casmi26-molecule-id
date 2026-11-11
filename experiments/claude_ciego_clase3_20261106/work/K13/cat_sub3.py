# Esteres de acidos biliares con fenoles/alcoholes en el catalogo local (train=1); nucleo colano
import sys, collections
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
core = Chem.MolFromSmarts('[CH3][CH1](CC[CX3](=O)[O,N])[CH1]1CC[CH1]2[CH1]3CC[CH1]4C[CH1,CH2]CC[C]4([CH3])[CH1]3CC[C]12[CH3]')
core2 = Chem.MolFromSmarts('C[CH1](CCC(=O)[O,N])C1CCC2C1(C)CCC1C2CCC2CCCCC12C')
arylester = Chem.MolFromSmarts('C(=O)Oc1ccccc1')
cumyl = Chem.MolFromSmarts('c1ccc(cc1)C(C)(C)c1ccccc1')
df = ct._catalog_df()
df = df[(df.source & 1) > 0]
print('train en catalogo', len(df))
rows = []
for s, m in zip(df.smiles, df.mass):
    mol = Chem.MolFromSmiles(s)
    if mol is None or not mol.HasSubstructMatch(core2):
        continue
    rows.append((m, s, mol))
print('derivados colanoicos en train', len(rows))
# resumen de esteres arilicos y cumilo
for m, s, mol in sorted(rows):
    if mol.HasSubstructMatch(arylester) or mol.HasSubstructMatch(cumyl):
        print(f'  ARYL {m:.4f} {D.CalcMolFormula(mol)} {s}')
# cuantos con formiato, con EDC, con N-etilo
pat = {'formiato': '[CH1](=O)O[CX4]', 'edc': 'CCN(C(=O)NCCCN(C)C)C(=O)', 'edc2': 'CCNC(=O)N(CCCN(C)C)C(=O)', 'NEt_amida': '[CH3][CH2][NH]C(=O)CC'}
for k, v in pat.items():
    p = Chem.MolFromSmarts(v)
    h = [(m, s) for m, s, mol in rows if mol.HasSubstructMatch(p)]
    print(k, len(h))
    for m, s in h[:15]:
        print('   ', round(m, 4), s)

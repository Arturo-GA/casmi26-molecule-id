# Amidas de acidos biliares en train: tipos de amina (dipeptidos, Pro, Lys), y entradas C34H54N2O7/C35H50N6O3/C39H54O5 en cualquier fuente
import sys, collections
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
core2 = Chem.MolFromSmarts('C[CH1](CCC(=O)[N])C1CCC2C1(C)CCC1C2CCC2CCCCC12C')
dipep = Chem.MolFromSmarts('C(=O)N[CX4]C(=O)N[CX4]C(=O)[OX2H1]')
pro = Chem.MolFromSmarts('C(=O)N1CCCC1C(=O)')
df = ct._catalog_df()
tr = df[(df.source & 1) > 0]
cnt = collections.Counter()
dp, pr = [], []
for s, m in zip(tr.smiles, tr.mass):
    mol = Chem.MolFromSmiles(s)
    if mol is None or not mol.HasSubstructMatch(core2):
        continue
    cnt['amida_colanoica'] += 1
    if mol.HasSubstructMatch(dipep): dp.append((m, s))
    if mol.HasSubstructMatch(pro): pr.append((m, s))
print(cnt, 'dipeptido', len(dp), 'Pro', len(pr))
for m, s in sorted(dp)[:40]: print('  DP', round(m,4), D.CalcMolFormula(Chem.MolFromSmiles(s)), s)
for m, s in sorted(pr)[:20]: print('  PRO', round(m,4), D.CalcMolFormula(Chem.MolFromSmiles(s)), s)

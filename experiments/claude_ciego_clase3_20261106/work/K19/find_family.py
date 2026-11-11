import sys
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
# cholane side chain C24 carbonyl with amide N, steroid ring system
core = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2(C)C(C(C)CCC(=O)N)CCC12')
pep = Chem.MolFromSmarts('C(=O)NC~C(=O)N')  # acyl-aa-amide (dipeptide-like)
out = []
for i, r in ids.iterrows():
    s = r.smiles
    if 'N' not in s or len(s) > 200:
        continue
    m = Chem.MolFromSmiles(s)
    if m is None or not m.HasSubstructMatch(core):
        continue
    out.append((r.formula, r.mono_mass, m.HasSubstructMatch(pep), s))
print('bile acid C24 amides in train:', len(out))
mode = sys.argv[1] if len(sys.argv) > 1 else 'pep'
for f, mm, p, s in sorted(out, key=lambda x: x[1]):
    if mode == 'pep' and not p:
        continue
    if mode == 'mass' and abs(mm - 592.3724) > 40:
        continue
    print(f'{f:<16} {mm:9.4f} pep={int(p)} {s}')

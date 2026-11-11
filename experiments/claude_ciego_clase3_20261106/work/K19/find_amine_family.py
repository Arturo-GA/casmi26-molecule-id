import collections
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
# cholane skeleton with C24 carbonyl (acid/amide/ester)
core = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2(C)C(C(C)CCC(=O))CCC12')
# ring carbon bonded to non-amide nitrogen
ringN = Chem.MolFromSmarts('[C;R][N;!$(NC=O);!$(N=*);!$(NS)]')
c24 = {
 'acid': Chem.MolFromSmarts('C(C)CCC(=O)[OH]'),
 'Gly': Chem.MolFromSmarts('C(C)CCC(=O)NCC(=O)[OH]'),
 'Tau': Chem.MolFromSmarts('C(C)CCC(=O)NCCS(=O)(=O)[OH]'),
}
rows = []
for i, r in ids.iterrows():
    s = r.smiles
    if 'N' not in s or len(s) > 220:
        continue
    m = Chem.MolFromSmiles(s)
    if m is None or not m.HasSubstructMatch(core) or not m.HasSubstructMatch(ringN):
        continue
    tag = 'other'
    for k, p in c24.items():
        if m.HasSubstructMatch(p):
            tag = k
    rows.append((tag, r.formula, r.mono_mass, s))
cnt = collections.Counter(t for t, *_ in rows)
print('ring-N cholanes:', len(rows), dict(cnt))
for t, f, mm, s in sorted(rows, key=lambda x: (x[0], x[2])):
    if t in ('other', 'acid', 'Tau'):
        print(f'{t:6} {f:<16} {mm:9.4f} {s}')

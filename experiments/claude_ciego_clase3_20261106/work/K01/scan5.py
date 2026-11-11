import os, re, collections
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
IDX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index'
ids = pd.read_parquet(f'{IDX}/identities.parquet')
steroid = Chem.MolFromSmarts('C1CC2CCC3C(CCC4CCCC34)C2CC1')
ringN = Chem.MolFromSmarts('[CH1;R]([CH2,CH1;R])([CH2,CH1;R])[NX3;!R]')
nacyl_ring = Chem.MolFromSmarts('[C;R][NX3;!R]([#6])C(=O)[CH3]')
oac = Chem.MolFromSmarts('[C;R]OC(=O)[CH3]')
FT = re.compile(r'([A-Z][a-z]?)(\d*)')
def parse(f):
    c = collections.Counter()
    for e, n in FT.findall(f): c[e] += int(n) if n else 1
    return c
def fstr(c):
    order = ['C', 'H'] + sorted(k for k in c if k not in ('C', 'H'))
    return ''.join(f'{e}{c[e] if c[e] != 1 else ""}' for e in order if c.get(e, 0) > 0)
cand = ids[ids.formula.str.contains('N') & ids.formula.str.match(r'^C(2[4-9]|3\d|4\d)H')]
lib = []
nacyl = []; oacl = []
for r in cand.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(steroid): continue
    if m.HasSubstructMatch(nacyl_ring): nacyl.append((r.formula, r.smiles))
    if m.HasSubstructMatch(ringN):
        lib.append((r.formula, r.smiles))
        if m.HasSubstructMatch(oac): oacl.append((r.formula, r.smiles))
print('ring-N steroid identities:', len(lib))
print('steroid with ring N-acetyl (tertiary/secondary):', len(nacyl))
for x in nacyl[:20]: print('   ', x)
print('ring-N with ring O-acetyl:', len(oacl))
for x in oacl[:20]: print('   ', x)
forms = set(ids.formula)
byform = ids.groupby('formula').smiles.apply(list).to_dict()
print('library members with +C2H2O or +C4H4O2 formula present in train:')
seen = set()
for f, s in lib:
    c = parse(f)
    for add, name in ((dict(C=2, H=2, O=1), '+Ac'), (dict(C=4, H=4, O=2), '+2Ac')):
        d = c.copy(); d.update(add); g = fstr(d)
        if g in forms and (g, name) not in seen:
            seen.add((g, name))
            print(f'  {f} {name} -> {g}: ' + ' | '.join(x[:80] for x in byform[g][:3]))

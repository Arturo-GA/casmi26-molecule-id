import sys, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
pats = {n: Chem.MolFromSmarts(s) for n, s in [a.split('=', 1) for a in sys.argv[1:]]}
smi = ids.smiles.to_numpy(); form = ids.formula.to_numpy()
# quick prefilter: must contain N and O
out = {n: [] for n in pats}
for i, s in enumerate(smi):
    if 'N' not in s or 'O' not in s:
        continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    for n, p in pats.items():
        if m.HasSubstructMatch(p):
            out[n].append(i)
for n, l in out.items():
    print('##', n, len(l))
    for i in l[:60]:
        print('  ', i, form[i], smi[i])

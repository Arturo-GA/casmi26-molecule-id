import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
DIR = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
X = {n: np.load(DIR / f'{n}.npy', mmap_mode='r') for n in ('prec','mode','adduct','lib','ident','mz','w')}
ids = pd.read_parquet(DIR / 'identities.parquet')
man = json.loads((DIR / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
patt = Chem.MolFromSmarts(sys.argv[1])
maxmass = float(sys.argv[2]) if len(sys.argv) > 2 else 400
loss = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else []
ident = np.asarray(X['ident']); add = np.asarray(X['adduct'])
sel = ids[ids.mono_mass < maxmass]
hits = []
for i, r in sel.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    if m is not None and m.HasSubstructMatch(patt):
        hits.append(i)
print(len(hits), 'identities match')
codeH = man['adducts'].get('[M+H]+')
for i in hits[:40]:
    r = ids.iloc[i]
    rows = np.flatnonzero((ident == i) & (add == codeH))
    print(f"== {r.smiles} {r.formula} mono {r.mono_mass:.4f} nH={len(rows)}")
    for row in rows[:3]:
        mz = np.asarray(X['mz'][row]); w = np.asarray(X['w'][row]); o = np.argsort(-w)
        pk = [(round(float(mz[j]),4), round(float(w[j]),2)) for j in o if mz[j] > 0]
        prec = float(X['prec'][row])
        lk = []
        for L in loss:
            j = np.flatnonzero(np.abs(mz - (prec - L)) < 0.005)
            lk.append(f"-{L}:{(round(float(w[j].max()),2) if len(j) else 0)}")
        print(f"   {inv_lib.get(int(X['lib'][row]))} prec {prec:.4f} {' '.join(lk)}: {pk[:12]}")

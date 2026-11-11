"""Print train spectra (top-16 peaks from tools/analog_index) for given SMILES identities.
Usage: python -I peek.py SMILES [SMILES ...] [--max N]
Only reads tools/analog_index (allowed tool data)."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

TOOLS = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools')
d = TOOLS / 'analog_index'
X = {n: np.load(d / f'{n}.npy', mmap_mode='r') for n in ('prec', 'mode', 'adduct', 'lib', 'ident', 'mz', 'w')}
ids = pd.read_parquet(d / 'identities.parquet')
man = json.loads((d / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}

args = sys.argv[1:]
mx = 6
if '--max' in args:
    i = args.index('--max'); mx = int(args[i + 1]); args = args[:i] + args[i + 2:]

te = rdMolStandardize.TautomerEnumerator()
def key14(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        m = te.Canonicalize(m)
    except Exception:
        pass
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14]

ident = np.asarray(X['ident'])
print('identities columns:', list(ids.columns))
for smi in args:
    k = key14(smi)
    hit = ids.index[ids['inchikey14'] == k].tolist() if 'inchikey14' in ids.columns else []
    print('=' * 100)
    print(smi, k, 'identity rows:', hit)
    for h in hit:
        rows = np.flatnonzero(ident == h)
        print(f'  {len(rows)} spectra; showing up to {mx}')
        rows = [r for r in rows if inv_add.get(int(X["adduct"][r]), "?") == "[M+H]+"]
        print(f"  [M+H]+ spectra: {len(rows)}")
        for r in rows[:mx]:
            mz = np.asarray(X['mz'][r], float); w = np.asarray(X['w'][r], float)
            ok = mz > 0
            pk = sorted(zip(mz[ok], w[ok] ** 2), key=lambda t: -t[1])
            mxw = pk[0][1] if pk else 1
            s = ' '.join(f'{m:.4f}:{v / mxw:.2f}' for m, v in pk)
            print(f"   prec {float(X['prec'][r]):.4f} {inv_add.get(int(X['adduct'][r]), '?')} {inv_lib.get(int(X['lib'][r]), '?')} | {s}")

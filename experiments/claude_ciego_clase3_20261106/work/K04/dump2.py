import sys, json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
man = json.loads((D / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
mz = np.load(D / 'mz.npy', mmap_mode='r'); w = np.load(D / 'w.npy', mmap_mode='r')
mode = np.load(D / 'mode.npy'); ident = np.load(D / 'ident.npy'); prec = np.load(D / 'prec.npy')
add = np.load(D / 'adduct.npy'); lib = np.load(D / 'lib.npy')
ids = pd.read_parquet(D / 'identities.parquet')
pat = sys.argv[1]; want = sys.argv[2].split(','); maxspec = int(sys.argv[3])
sel_ids = np.flatnonzero(ids.smiles.to_numpy() == pat)
for k in sel_ids:
    rows = np.flatnonzero(ident == k)
    rows = [i for i in rows if inv_add.get(int(add[i])) in want]
    print('==', ids.iloc[k].formula, pat[:60], 'n', len(rows))
    for i in rows[:maxspec]:
        m = np.asarray(mz[i]); ww = np.asarray(w[i]); o = np.argsort(m)
        it = ww**2; it = it / it.max()
        print(f"  prec {prec[i]:.4f} {inv_add.get(int(add[i]),'?')} {inv_lib.get(int(lib[i]),'?')}")
        print('   ', '  '.join(f"{m[j]:.4f}:{it[j]:.2f}" for j in o if m[j] > 0))

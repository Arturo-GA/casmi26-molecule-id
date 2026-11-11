"""Find train spectra (tools/analog_index top-16 peaks) containing a set of fragment m/z values.
Usage: python -I cooc.py --mz 160.0757 190.0863 [--tol 0.005] [--prec-lo A --prec-hi B] [--show 60]"""
import sys, json, argparse, collections
from pathlib import Path
import numpy as np
import pandas as pd

TOOLS = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools')
d = TOOLS / 'analog_index'
X = {n: np.load(d / f'{n}.npy', mmap_mode='r') for n in ('prec', 'mode', 'adduct', 'lib', 'ident', 'mz', 'w')}
ids = pd.read_parquet(d / 'identities.parquet')
man = json.loads((d / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}

ap = argparse.ArgumentParser()
ap.add_argument('--mz', type=float, nargs='+', required=True)
ap.add_argument('--tol', type=float, default=0.005)
ap.add_argument('--prec-lo', type=float, default=0)
ap.add_argument('--prec-hi', type=float, default=1e9)
ap.add_argument('--show', type=int, default=60)
ap.add_argument('--minrel', type=float, default=0.0, help='min relative intensity of each target peak')
a = ap.parse_args()

prec = np.asarray(X['prec'])
mode = np.asarray(X['mode'])
sel = np.flatnonzero((mode == 1) & (prec >= a.prec_lo) & (prec <= a.prec_hi))
hits = collections.defaultdict(list)
for st in range(0, len(sel), 200000):
    ix = sel[st:st + 200000]
    mz = np.asarray(X['mz'][ix], np.float32)
    w = np.asarray(X['w'][ix], np.float32) ** 2
    wmax = w.max(axis=1, keepdims=True) + 1e-9
    rel = w / wmax
    ok = np.ones(len(ix), bool)
    for t in a.mz:
        m = (np.abs(mz - t) <= a.tol) & (rel >= a.minrel)
        ok &= m.any(axis=1)
    for j in np.flatnonzero(ok):
        r = ix[j]
        hits[int(X['ident'][r])].append(r)
print(f'{len(hits)} identities; {sum(len(v) for v in hits.values())} spectra')
items = sorted(hits.items(), key=lambda kv: -len(kv[1]))[:a.show]
for i, rows in items:
    r = rows[0]
    rid = ids.iloc[i]
    mz = np.asarray(X['mz'][r], float); w = np.asarray(X['w'][r], float) ** 2
    ok = mz > 0
    pk = sorted(zip(mz[ok], w[ok]), key=lambda t: -t[1])
    mxw = pk[0][1]
    s = ' '.join(f'{m:.4f}:{v / mxw:.2f}' for m, v in pk[:12])
    print(f"n={len(rows):3d} {rid.formula:<14} {rid.mono_mass:9.4f} {rid.smiles}")
    print(f"      prec {float(X['prec'][r]):.4f} {inv_add.get(int(X['adduct'][r]), '?')} {inv_lib.get(int(X['lib'][r]), '?')} | {s}")

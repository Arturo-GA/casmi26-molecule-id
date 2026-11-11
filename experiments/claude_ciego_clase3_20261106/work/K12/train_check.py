"""Train analog-index check (tools/analog_index): for identities matching a SMARTS, look in their [M+H]+ top-16 peaks
for a given neutral loss (or fixed ion) and report how often / how intense. Read-only, CPU 1 thread."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
IDX = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ap = argparse.ArgumentParser()
ap.add_argument('--smarts', required=True); ap.add_argument('--loss', type=float, action='append', default=[])
ap.add_argument('--ion', type=float, action='append', default=[]); ap.add_argument('--prefilter', default='')
ap.add_argument('--show', type=int, default=30); ap.add_argument('--maxmass', type=float, default=700)
a = ap.parse_args()
ids = pd.read_parquet(IDX / 'identities.parquet')
man = json.loads((IDX / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}; inv_lib = {v: k for k, v in man['libs'].items()}
pat = Chem.MolFromSmarts(a.smarts)
cand = ids[(ids.mono_mass < a.maxmass)]
if a.prefilter:
    for tok in a.prefilter.split('|'):
        cand = cand[cand.smiles.str.contains(tok, regex=False, na=False)]
hit = []
for i, s in zip(cand.index, cand.smiles):
    m = Chem.MolFromSmiles(s)
    if m is not None and m.HasSubstructMatch(pat):
        hit.append(i)
print(f'{len(hit)} identities match')
ident = np.asarray(np.load(IDX / 'ident.npy', mmap_mode='r'))
prec = np.load(IDX / 'prec.npy', mmap_mode='r'); add = np.asarray(np.load(IDX / 'adduct.npy', mmap_mode='r'))
lib = np.load(IDX / 'lib.npy', mmap_mode='r'); mz = np.load(IDX / 'mz.npy', mmap_mode='r'); w = np.load(IDX / 'w.npy', mmap_mode='r')
code_h = man['adducts']['[M+H]+']
hs = set(hit)
rows_all = np.flatnonzero(np.isin(ident, list(hs)) & (add == code_h))
by = {}
for r in rows_all:
    by.setdefault(int(ident[r]), []).append(r)
for k, (i, rows) in enumerate(by.items()):
    if k >= a.show:
        break
    out = []
    for r in rows[:6]:
        pk = [(float(x), float(y) ** 2) for x, y in zip(mz[r], w[r]) if x > 0]
        mx = max(p[1] for p in pk) if pk else 1
        p0 = float(prec[r]); tags = []
        for L in a.loss:
            v = [p[1] / mx for p in pk if abs(p[0] - (p0 - L)) < 0.01]
            tags.append(f'-{L:.3f}:{max(v):.2f}' if v else f'-{L:.3f}:0')
        for I in a.ion:
            v = [p[1] / mx for p in pk if abs(p[0] - I) < 0.01]
            tags.append(f'{I:.3f}:{max(v):.2f}' if v else f'{I:.3f}:0')
        top = ' '.join(f'{x:.3f}:{y / mx:.2f}' for x, y in sorted(pk, key=lambda t: -t[1])[:6])
        out.append(f'      {inv_lib.get(int(lib[r]))} p{p0:.3f} [{" ".join(tags)}]  {top}')
    print(f'--- {ids.smiles[i]}  ({len(rows)} [M+H]+ spectra)'); print('\n'.join(out))

"""Train analog index: spectra labelled [M+NH4]+ whose top peaks contain EDC-derived ions (156.1495 EDC+H, 129.1022
DMAPA-NCO+H, 174.1601 EDU+H, 103.1230 DMAPA+H). For each: identity, formula, and X+NH3-EDC (the hypothetical acid
part if the measured species were an EDC N-acylurea). Read-only."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import json, re, collections
from pathlib import Path
import numpy as np, pandas as pd
IDX = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(IDX / 'identities.parquet')
man = json.loads((IDX / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
add = np.asarray(np.load(IDX / 'adduct.npy', mmap_mode='r'))
rows = np.flatnonzero(add == man['adducts']['[M+NH4]+'])
mz = np.load(IDX / 'mz.npy', mmap_mode='r'); w = np.load(IDX / 'w.npy', mmap_mode='r')
ident = np.load(IDX / 'ident.npy', mmap_mode='r'); prec = np.load(IDX / 'prec.npy', mmap_mode='r'); lib = np.load(IDX / 'lib.npy', mmap_mode='r')
ions = {'EDC': 156.1495, 'DMAPA-NCO': 129.1022, 'EDU': 174.1601, 'DMAPA': 103.1230}
FT = re.compile(r'([A-Z][a-z]?)(\d*)')
def parse(f):
    c = collections.Counter()
    for e, n in FT.findall(f or ''):
        c[e] += int(n) if n else 1
    return c
def fstr(c):
    return ''.join(f'{e}{c[e] if c[e] != 1 else ""}' for e in ['C', 'H', 'N', 'O', 'S', 'F', 'Cl', 'Br'] if c.get(e, 0) > 0) + \
        ('' if all(v >= 0 for v in c.values()) else ' (neg)')
edc = parse('C8H17N3'); nh3 = parse('NH3')
cnt = collections.Counter(); out = []
for r in rows:
    pk = [(float(a), float(b) ** 2) for a, b in zip(mz[r], w[r]) if a > 0]
    if not pk:
        continue
    mx = max(p[1] for p in pk)
    tags = [k for k, v in ions.items() if any(abs(a - v) < 0.004 and b / mx >= 0.1 for a, b in pk)]
    cnt[inv_lib.get(int(lib[r]))] += 1
    if len(tags) >= 2 or 'EDC' in tags:
        i = int(ident[r]); f = parse(ids.formula[i])
        z = f + nh3; z.subtract(edc)
        out.append((inv_lib.get(int(lib[r])), float(prec[r]), ids.formula[i], fstr(z), ','.join(tags), ids.smiles[i]))
print('[M+NH4]+ spectra per library:', dict(cnt))
print(len(out), 'with >=2 EDC ions (or EDC+H) at >=10%')
seen = set()
for o in out:
    if o[5] in seen:
        continue
    seen.add(o[5])
    print(f'{o[0]:<11} p{o[1]:.3f} {o[2]:<14} X+NH3-EDC={o[3]:<14} [{o[4]}]  {o[5]}')

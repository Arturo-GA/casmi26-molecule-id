import json, numpy as np, pandas as pd, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); ident = np.load(d/'ident.npy')
mh = man['adducts']['[M+H]+']
mono = ids.mono_mass.to_numpy()
sel = np.flatnonzero((mode == 1) & (add == mh) & (mono[ident] < 320) & (mono[ident] > 120))
mz = np.load(d/'mz.npy')[sel]; w = (np.load(d/'w.npy')[sel].astype(np.float32))**2
P = (mono[ident[sel]] + 1.007276)[:, None]
L = 56.0262
j = (np.abs((P - mz) - L) <= 0.005) & (mz > 0)
lw = np.where(j, w, 0).max(axis=1)
ok = np.flatnonzero(lw >= 0.15)
best = {}
for k in ok:
    i = int(ident[sel[k]])
    if i not in best or lw[k] > lw[best[i]]: best[i] = k
print(len(best), 'identities with C3H4O loss >= 0.15')
for i, k in sorted(best.items(), key=lambda kv: mono[kv[0]]):
    m = mz[k]; ww = w[k]; o = np.argsort(-ww)
    pk = ' '.join(f'{m[q]:.3f}:{ww[q]:.2f}' for q in o[:5] if m[q] > 0)
    print(f'{lw[k]:.2f} {ids.iloc[i].formula:12s} {ids.iloc[i].smiles[:60]:60s} | {pk}')

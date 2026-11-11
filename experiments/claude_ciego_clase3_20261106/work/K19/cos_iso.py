# Compare K19 views against train [M+H]+ spectra of selected structures (top16 peaks), simple cosine on fragments < cutoff
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
P = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K19.json")
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
ident = np.asarray(np.load(D/'ident.npy', mmap_mode='r'))
prec = np.load(D/'prec.npy', mmap_mode='r'); add = np.load(D/'adduct.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r'); w = np.load(D/'w.npy', mmap_mode='r')
pk = json.loads(P.read_text())
view = int(sys.argv[1]); cutoff = float(sys.argv[2]); smiles = sys.argv[3:]
q = np.array(pk['spectra'][view-1]['peaks'])
q = q[(q[:,0] < cutoff + 0.5) & (q[:,0] > 60)]
def cos(a, b, tol=0.01):
    # a,b arrays (mz, int); sqrt-weighted greedy matching
    wa = np.sqrt(a[:,1]); wb = np.sqrt(b[:,1])
    wa /= np.linalg.norm(wa); wb /= np.linalg.norm(wb)
    s = 0; used = set()
    for i in np.argsort(-wa):
        d = np.abs(b[:,0] - a[i,0]); j = np.argmin(d)
        if d[j] <= tol and j not in used:
            used.add(j); s += wa[i]*wb[j]
    return s
for smi in smiles:
    sel = ids.index[ids.smiles == smi].tolist()
    for i in sel:
        rows = [r for r in np.flatnonzero(ident == i) if int(add[r]) == man['adducts']['[M+H]+']]
        vals = []
        for r in rows:
            t = np.array([(float(m), float(x)**2) for m, x in zip(mz[r], w[r]) if 60 < m < cutoff + 0.5])
            if len(t) == 0: continue
            vals.append(round(cos(q, t), 3))
        print(len(rows), 'MH spectra; cos', vals, smi)

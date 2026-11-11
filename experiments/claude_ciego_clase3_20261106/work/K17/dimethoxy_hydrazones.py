import json, sys
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(D / 'ident.npy', mmap_mode='r'))
prec = np.load(D / 'prec.npy', mmap_mode='r'); add = np.load(D / 'adduct.npy', mmap_mode='r'); lib = np.load(D / 'lib.npy', mmap_mode='r')
mz = np.load(D / 'mz.npy', mmap_mode='r'); w = np.load(D / 'w.npy', mmap_mode='r')
# patterns: ArCH=N-N with dimethoxy positions (no Cl on ring)
pats = {
 '3,4': '[CH1](=N[N])c1cc(O[CH3])c(O[CH3])cc1',
 '3,5': '[CH1](=N[N])c1cc(O[CH3])cc(O[CH3])c1',
 '2,4': '[CH1](=N[N])c1c(O[CH3])cc(O[CH3])cc1',
 '2,5': '[CH1](=N[N])c1c(O[CH3])ccc(O[CH3])c1',
 '2,3': '[CH1](=N[N])c1c(O[CH3])c(O[CH3])ccc1',
 '2,6': '[CH1](=N[N])c1c(O[CH3])cccc1(O[CH3])',
}
pq = {k: Chem.MolFromSmarts(v) for k, v in pats.items()}
targets = {'ArCNH+164.071': 164.0706, '-CH3 149.047': 149.0471, '-2CH3 134.024': 134.0237, 'ArCH=NH+. 165.078': 165.0784, '-CH3 from165 150.055': 150.0550}
smis = ids.smiles.tolist()
hits = {k: [] for k in pats}
for i, s in enumerate(smis):
    if 'N' not in s or s.count('O') < 2 or 'Cl' in s: continue
    if '=N' not in s and 'N=' not in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    nOMe = len(m.GetSubstructMatches(Chem.MolFromSmarts('cO[CH3]')))
    if nOMe != 2: continue
    for k, q in pq.items():
        if m.HasSubstructMatch(q):
            hits[k].append(i)
for k, lst in hits.items():
    print('#####', k, len(lst))
    for t in lst[:8]:
        rows = np.flatnonzero(ident == t)
        best = None
        out = []
        for row in rows:
            if inv_add.get(int(add[row])) != '[M+H]+': continue
            mm = np.asarray(mz[row]); ww = np.asarray(w[row]); ok = mm > 0
            inten = ww ** 2; inten = inten / inten.max()
            found = []
            for name, tm in targets.items():
                j = np.flatnonzero(ok & (np.abs(mm - tm) < 0.005))
                found.append(f"{inten[j].max():.2f}" if len(j) else '-')
            out.append(' '.join(found))
        print(' ', smis[t], '|', ' ; '.join(out[:6]))
print('cols:', list(targets))

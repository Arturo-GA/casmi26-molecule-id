import os, sys, json, collections
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
IDX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index'
ids = pd.read_parquet(f'{IDX}/identities.parquet')
man = json.loads(open(f'{IDX}/manifest.json').read())
inv_add = {v: k for k, v in man['adducts'].items()}
ident = np.asarray(np.load(f'{IDX}/ident.npy', mmap_mode='r'))
add = np.asarray(np.load(f'{IDX}/adduct.npy', mmap_mode='r'))
prec = np.load(f'{IDX}/prec.npy', mmap_mode='r')
mz = np.load(f'{IDX}/mz.npy', mmap_mode='r'); w = np.load(f'{IDX}/w.npy', mmap_mode='r')
# cholanoic acid with free COOH, ring N substituent, numbered SMARTS via template
tmpl = Chem.MolFromSmiles('CC(CCC(=O)O)C1CCC2C3CCC4CCCCC4(C)C3CCC12C')
# map atom indices of template to steroid numbering
# template atoms: 0 C21,1 C20,2 C22,3 C23,4 C24,5 O,6 OH,7 C17,8 C16,9 C15,10 C14,11 C8,12 C7,13 C6,14 C5,15 C4,16 C3,17 C2,18 C1,19 C10,20 C19,21 C9,22 C11,23 C12,24 C13,25 C18
num = {7:17,8:16,9:15,10:14,11:8,12:7,13:6,14:5,15:4,16:3,17:2,18:1,19:10,21:9,22:11,23:12,24:13}
targets = [357.2788, 339.2682, 321.2577, 247.1693, 215.1794, 133.1012, 109.1012, 486.3215, 396.3261]
want = sys.argv[1] if len(sys.argv) > 1 else 'ringN'
cand = ids[ids.formula.str.match(r'^C(2[4-9]|3\d|4\d)H')]
out = []
for r in cand.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None: continue
    mt = m.GetSubstructMatches(tmpl)
    if not mt: continue
    mt = mt[0]
    subs = []
    for ti, pos in num.items():
        a = m.GetAtomWithIdx(mt[ti])
        for nb in a.GetNeighbors():
            if nb.GetIdx() in mt: continue
            subs.append(f'{pos}{nb.GetSymbol()}')
    hasN = any(s.endswith('N') for s in subs)
    if want == 'ringN' and not hasN: continue
    if want == 'free' and (hasN or 'N' in r.formula): continue
    rows = np.flatnonzero(ident == r.Index)
    for row in rows:
        if inv_add.get(int(add[row])) != '[M+H]+': continue
        pk = {round(float(x), 3): float(y) ** 2 for x, y in zip(mz[row], w[row]) if x > 0}
        flags = []
        for t in targets:
            hit = [v for k, v in pk.items() if abs(k - t) < 0.006]
            flags.append(f'{max(hit):.2f}' if hit else '  - ')
        out.append((','.join(sorted(subs)), r.formula, ' '.join(flags), r.smiles))
        break
print('subs | formula | 357 339 321 247 215 133 109 486 396')
for o in [x for x in sorted(out) if x[0] not in ("12O,3N,7O","3N")]:
    print(f'{o[0]:<18} {o[1]:<14} {o[2]}  {o[3][:90]}')
print(len(out))

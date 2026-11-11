import json, numpy as np, pandas as pd, collections, math
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
ident = np.load(D / 'ident.npy'); mz = np.load(D / 'mz.npy', mmap_mode='r'); add = np.load(D/'adduct.npy')
st = pd.read_csv('train_steroids.csv')
# cholane C24 skeleton with side chain
chol = Chem.MolFromSmarts('[CH1](C)(CC[CX3](=O)[N,O])C1CCC2C3CCC4CCCCC4(C)C3CCC12C')
pos = {}
# atom maps: build generic skeleton with ring-atom labels via explicit SMARTS for substituent at positions
S = {
 '3': 'C1CC([!#1;!C;!c])CC2CCC3C4CCCC4CCC3C12',
}
def classify(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or not m.HasSubstructMatch(chol): return None
    # positions via a mapped template
    tmpl = Chem.MolFromSmarts('[CH1:20](C)(CC[CX3](=O)[N,O])[C:17]1[C:16][C:15][C:14]2[C:8]3[C:7][C:6][C:5]4[C:4][C:3][C:2][C:1][C:10]4(C)[C:9]3[C:11][C:12][C:13]12C')
    mt = m.GetSubstructMatch(tmpl)
    if not mt: return None
    idx = {tmpl.GetAtomWithIdx(i).GetAtomMapNum(): a for i, a in enumerate(mt)}
    subs = {}
    for p in (3, 6, 7, 12):
        a = m.GetAtomWithIdx(idx[p])
        for nb in a.GetNeighbors():
            if nb.GetIdx() not in mt:
                if nb.GetSymbol() == 'O' and nb.GetTotalNumHs() == 1: subs[p] = 'OH'
                elif nb.GetSymbol() == 'N': subs[p] = 'N'
                elif nb.GetSymbol() == 'O': subs[p] = 'OR'
        for b in a.GetBonds():
            o = b.GetOtherAtom(a)
            if b.GetBondTypeAsDouble() == 2 and o.GetSymbol() == 'O': subs[p] = 'oxo'
    return subs
cls = {}
for _, r in st.iterrows():
    s = classify(r.smiles)
    if s is None: continue
    key = None
    oh = sorted(p for p, v in s.items() if v == 'OH' and p != 3)
    if s.get(3) in ('OH', 'N') and len([v for v in s.values() if v in ('oxo','OR')]) == 0:
        if oh == [7]: key = '3X,7OH'
        elif oh == [12]: key = '3X,12OH'
        elif oh == [6]: key = '3X,6OH'
    if key: cls[r.i] = key
print(collections.Counter(cls.values()))
rows = np.flatnonzero(np.isin(ident, list(cls)) & (add == 0))
M = np.asarray(mz[rows]); C = np.array([cls[int(ident[x])] for x in rows])
pk = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K19.json"))
for s in pk['spectra']:
    peaks = [p for p in s['peaks'] if 100 < p[0] < 335 and p[1] >= 0.05]
    print('== view', s['view'])
    ll = collections.Counter()
    for p in peaks:
        h = (np.abs(M - p[0]) <= 0.004).any(axis=1)
        line = []
        for k in ('3X,7OH', '3X,12OH', '3X,6OH'):
            n = (C == k).sum(); f = (h & (C == k)).sum() / max(n, 1)
            ll[k] += math.log(f + 0.01)
            line.append(f'{k}:{f:.2f}')
        print(f"  {p[0]:.4f} ({p[1]:.2f})  " + '  '.join(line))
    base = ll['3X,7OH']
    print('  loglik rel. to 7OH:', {k: round(v - base, 2) for k, v in ll.items()})

import collections
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
T = Chem.MolFromSmarts('[C:1]1[C:2][C:3][C:4][C:5]2[C:6][C:7][C:8]3[C:9]([C:10]12[CH3:19])[C:11][C:12][C:13]4([CH3:18])[C:14]3[C:15][C:16][C:17]4[C:20]([CH3:21])[C:22][C:23][C:24]=O')
idx = {a.GetAtomMapNum(): i for i, a in enumerate(T.GetAtoms())}
def subst(m, match):
    out = {}
    core = set(match)
    for pos in (1, 2, 3, 4, 6, 7, 11, 12, 15, 16):
        a = m.GetAtomWithIdx(match[idx[pos]])
        for nb in a.GetNeighbors():
            if nb.GetIdx() in core: continue
            sym = nb.GetSymbol()
            if sym == 'O':
                b = m.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx())
                if b.GetBondTypeAsDouble() == 2: out[pos] = 'oxo'
                elif nb.GetTotalNumHs() == 1: out[pos] = 'OH'
                else: out[pos] = 'OR'
            elif sym == 'N': out[pos] = 'N'
            else: out[pos] = sym
    return out
cnt = collections.Counter(); ex = {}
for i, r in ids.iterrows():
    s = r.smiles
    if 'N' not in s or len(s) > 220: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    mt = m.GetSubstructMatch(T)
    if not mt: continue
    sb = subst(m, mt)
    if 'N' not in sb.values(): continue
    key = ' '.join(f'{k}:{v}' for k, v in sorted(sb.items()))
    cnt[key] += 1; ex.setdefault(key, s)
for k, v in cnt.most_common(30):
    print(v, k, ex[k])

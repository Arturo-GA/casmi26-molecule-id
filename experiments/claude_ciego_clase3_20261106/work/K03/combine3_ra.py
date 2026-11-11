import json, collections
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
OUT = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K03")
B = json.load(open(OUT / 'ra_blocks.json'))
def comp(smi):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    return collections.Counter(a.GetSymbol() for a in m.GetAtoms())
def key(c): return tuple(sorted((k, v) for k, v in c.items() if v))
A = [(s, n) for s, n in B['amines'] if n >= 3]
C = [(s, n) for s, n in B['carbs'] if n >= 3]
print('amines', len(A), 'carbs', len(C))
target = collections.Counter({'C': 37, 'H': 62, 'N': 2, 'O': 8})
cidx = collections.defaultdict(list); cc = []
for s, n in C:
    c = comp(s); cidx[key(c)].append((s, n)); cc.append((s, n, c))
res = []
for s, n in A:
    a = comp(s)
    # amine must have primary NH2 to take two carbonyls (or a secondary + ...)
    m = Chem.MolFromSmiles(s)
    nh2 = len(m.GetSubstructMatches(Chem.MolFromSmarts('[NX3;H2;!$(N-C=O)]')))
    nh = len(m.GetSubstructMatches(Chem.MolFromSmarts('[NX3;H1,H2;!$(N-C=O)]')))
    if nh2 < 1 and nh < 2: continue
    rest = target.copy(); rest.subtract(a)
    if any(v < 0 for v in rest.values()): continue
    for s1, n1, c1 in cc:
        need = rest.copy(); need.subtract(c1)
        if any(v < 0 for v in need.values()): continue
        for s2, n2 in cidx.get(key(need), []):
            if s2 < s1: continue
            res.append((n * n1 * n2, s, s1, s2))
res.sort(reverse=True)
print('triples', len(res))
for r in res[:60]: print(r)

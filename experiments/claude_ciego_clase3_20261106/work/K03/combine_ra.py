import json, collections, itertools
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit.Chem import AllChem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
OUT = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K03")
B = json.load(open(OUT / 'ra_blocks.json'))
mincount = 1
def comp(smi):
    m = Chem.MolFromSmiles(smi); m = Chem.AddHs(m)
    c = collections.Counter(a.GetSymbol() for a in m.GetAtoms())
    return c
def key(c):
    return tuple(sorted((k, v) for k, v in c.items() if v))
A = [(s, n) for s, n in B['amines'] if n >= mincount]
C = [(s, n) for s, n in B['carbs'] if n >= mincount]
print('amines', len(A), 'carbs', len(C))
target = collections.Counter({'C': 37, 'H': 62, 'N': 2, 'O': 7})
cidx = collections.defaultdict(list)
ccomp = {}
for s, n in C:
    c = comp(s); ccomp[s] = c; cidx[key(c)].append((s, n))
res = []
for s, n in A:
    a = comp(s)
    need = target.copy(); need.subtract(a)
    if any(v < 0 for v in need.values()): continue
    for cs, cn in cidx.get(key(need), []):
        res.append((n * cn, s, n, cs, cn))
res.sort(reverse=True)
rxn = AllChem.ReactionFromSmarts('[CX3:1]=[OX1].[NX3;H2,H1;!$(N-C=O):2]>>[C:1]-[N:2]')
seen = set()
print('pairs', len(res))
for sc, s, n, cs, cn in res[:80]:
    prods = rxn.RunReactants((Chem.MolFromSmiles(cs), Chem.MolFromSmiles(s)))
    ps = set()
    for p in prods:
        try:
            pm = p[0]; Chem.SanitizeMol(pm); ps.add(Chem.MolToSmiles(pm))
        except Exception: pass
    print(f"{sc:6d} amine[{n}] {s}  +  carbonyl[{cn}] {cs}  ->  {' | '.join(sorted(ps))[:300]}")

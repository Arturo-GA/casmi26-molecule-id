import sys, itertools, json, time
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
import pubchem as pc

def build(subs, head='C=NN=C(N)N'):
    # subs: dict pos(2..6)->'Cl'|'OC'
    # ring atoms c1..c6, c1 carries head
    parts = []
    s = 'c1(' + head + ')'
    for p in range(2, 7):
        x = subs.get(p)
        s += f'c({x})' if x else 'c'
    s = s.replace('c1(', 'c1(', 1) + ''
    # close ring: last atom closes to c1
    s = s[:-0] if False else s
    s = s + '1'
    # move ring closure digit to last atom
    return s

seen = {}
rows = []
for clp in range(2, 7):
    for ome in itertools.combinations([p for p in range(2, 7) if p != clp], 2):
        subs = {clp: 'Cl', ome[0]: 'OC', ome[1]: 'OC'}
        smi = build(subs)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            print('bad', smi); continue
        can = Chem.MolToSmiles(m)
        ik = MolToInchiKey(m)[:14]
        if ik in seen: continue
        # canonical locants: mirror 2<->6, 3<->5
        mir = {2: 6, 3: 5, 4: 4, 5: 3, 6: 2}
        a = (clp, tuple(sorted(ome)))
        b = (mir[clp], tuple(sorted(mir[o] for o in ome)))
        lab = min(a, b, key=lambda t: (tuple(sorted([t[0]] + list(t[1]))), t))
        name = f"{lab[0]}-Cl-{lab[1][0]},{lab[1][1]}-diOMe"
        seen[ik] = name
        rows.append((name, can, ik))
print(len(rows))
out = []
for name, can, ik in sorted(rows):
    try:
        cids = pc.identity_cids(can, 'same_connectivity')
    except Exception as e:
        cids = f'ERR {e}'
    print(f'{name:18s} {ik} cids={cids if isinstance(cids,str) else cids[:8]} {can}')
    out.append({'name': name, 'smiles': can, 'ik14': ik, 'cids': cids if not isinstance(cids, str) else []})
json.dump(out, open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K17/isomers_pubchem.json", 'w'), indent=1)

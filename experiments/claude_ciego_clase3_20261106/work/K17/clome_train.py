import json
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
ome = Chem.MolFromSmarts('[OX2]([CH3])')

def classify(m):
    ri = m.GetRingInfo()
    res = []
    for ring in ri.AtomRings():
        if len(ring) != 6: continue
        atoms = [m.GetAtomWithIdx(i) for i in ring]
        if not all(a.GetSymbol() == 'C' and a.GetIsAromatic() for a in atoms): continue
        subs = []
        for k, a in enumerate(atoms):
            lab = 'H'
            for nb in a.GetNeighbors():
                if nb.GetIdx() in ring: continue
                if nb.GetSymbol() == 'Cl': lab = 'Cl'
                elif nb.GetSymbol() == 'O' and nb.GetDegree() == 2 and any(x.GetSymbol() == 'C' and x.GetDegree() == 1 for x in nb.GetNeighbors()): lab = 'OMe'
                elif nb.GetSymbol() == 'C': lab = 'C'
                else: lab = 'X'
            subs.append(lab)
        if subs.count('Cl') == 1 and subs.count('OMe') == 2 and subs.count('C') == 1 and subs.count('X') == 0:
            i0 = subs.index('C')
            # orient: number from C=1, go both directions, take lexicographically smallest locant set
            best = None
            for d in (1, -1):
                pos = {}
                for k in range(6):
                    lab = subs[(i0 + d * k) % 6]
                    pos.setdefault(lab, []).append(k + 1)
                key = (pos['Cl'][0], tuple(pos['OMe']))
                cand = f"{pos['Cl'][0]}-Cl-{pos['OMe'][0]},{pos['OMe'][1]}-diOMe"
                # canonical: smallest tuple of all locants
                loc = tuple(sorted(pos['Cl'] + pos['OMe']))
                if best is None or loc < best[0] or (loc == best[0] and key < best[1]):
                    best = (loc, key, cand)
            res.append(best[2])
    return res

rows = []
for i, s in enumerate(ids.smiles.tolist()):
    if 'Cl' not in s or s.count('O') < 2: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    c = classify(m)
    if c:
        rows.append((i, c[0], ids.formula.iloc[i], s))
from collections import Counter
print(Counter(r[1] for r in rows))
for r in sorted(rows, key=lambda r: r[1]):
    print(r)

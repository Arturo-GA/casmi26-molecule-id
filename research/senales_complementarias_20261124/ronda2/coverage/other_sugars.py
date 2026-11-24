import sys
sys.argv = [sys.argv[0]]
src = open(r"C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w2/coverage/glyco_ceiling.py", encoding="utf-8").read()
src = src.split("# ---------- membership sets ----------")[0]
exec(src)
from collections import Counter
c = Counter(); ex = {}
for r in mols.itertuples():
    m = Chem.MolFromSmiles(r.normalized_smiles)
    res = cleave(m) if m is not None else None
    if res and res.get('agly') is not None:
        for f in res['sugars']:
            if f not in SUGAR_FORMULA:
                c[f] += 1; ex.setdefault(f, r.normalized_smiles)
print(c.most_common(20))
for f, s in list(ex.items())[:8]:
    print(f, s[:160])

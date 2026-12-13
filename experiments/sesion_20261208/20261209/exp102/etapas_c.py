"""EXP102: did C degrade any stage? Compare its audits against A's, the run that scored 0,532.

The "processed_molecules: 12, is_full_run: false" in C's receipt is NOT a degradation: every Kaggle
submission run on disk shows exactly that, A's included (exp98/out_arm1). The 607/is_full_run=true
runs are the local panel replays, a different mode. So the check that matters is per-stage counts.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
A = R / 'exp98/out_arm1'
C = R / 'exp102/cartera_c_out'

print(f'A = {A.relative_to(R)}   C = {C.relative_to(R)}\n')
nombres = sorted({p.name for p in A.glob('*.json')} | {p.name for p in C.glob('*.json')})
for n in nombres:
    pa, pc = A / n, C / n
    if not pa.is_file() or not pc.is_file():
        print(f'{n}: solo en {"A" if pa.is_file() else "C"}  <-- revisar')
        continue
    try:
        da, dc = (json.loads(p.read_text(encoding='utf-8')) for p in (pa, pc))
    except Exception as e:
        print(f'{n}: no se puede leer ({e})')
        continue
    if not isinstance(da, dict) or not isinstance(dc, dict):
        continue
    difs = []
    for k in sorted(set(da) | set(dc)):
        va, vc = da.get(k, '<ausente>'), dc.get(k, '<ausente>')
        if json.dumps(va, sort_keys=True) != json.dumps(vc, sort_keys=True):
            difs.append((k, va, vc))
    if not difs:
        print(f'{n}: IDENTICO')
    else:
        print(f'{n}: {len(difs)} campos distintos')
        for k, va, vc in difs:
            sa, sc = json.dumps(va)[:70], json.dumps(vc)[:70]
            print(f'    {k:22s} A={sa}  C={sc}')

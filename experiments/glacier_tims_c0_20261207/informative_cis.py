"""C0, lectura informativa posterior al criterio (no decide nada): IC95 pareados de los grupos que evaluate.py solo
resume (P3 en los dos modos, [M+CH2O2-H]- y [M+Na]+ de todos los paneles). Mismas funciones, semilla y remuestreo que
evaluate.py; escrito despues de leer evaluation.json, por eso solo informa.

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\informative_cis.py

Escribe results/informative_cis.json.
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('c0_evaluate', HERE / 'evaluate.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

it = pd.read_parquet(ev.PRIV / 'items.parquet')
cd = pd.read_parquet(ev.PRIV / 'cands.parquet')
cands = cd.groupby('mid', sort=False).cand.agg(list).to_dict()
truth = cd[cd.is_truth].set_index('mid').cand.to_dict()
choice = json.loads((ev.POD / 'io' / 'choice.json').read_text(encoding='utf-8'))
C, C2 = choice['C'], choice['C2']
scores = {}
for sset in ('decide', 'other', 'wide'):
    scores.setdefault('F', {}).update(ev.load_f(sset))
    for arm in {'Z', C, C2}:
        scores.setdefault(arm, {}).update(ev.load_runner(arm, sset))
P = ev.Panel(it, cands, truth, scores)


def mids(**q):
    s = it
    for k, v in q.items():
        s = s[s[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
    return list(s.mid)


groups = {
    'P3_pos': mids(set='other', panel='P3', adduct='[M+H]+'),
    'P3_neg': mids(set='other', panel='P3', adduct='[M-H]-'),
    'formate_all_panels': mids(adduct='[M+CH2O2-H]-'),
    'Na_all_panels': mids(adduct='[M+Na]+'),
}
out = dict(note='informativo, posterior al criterio; no decide', C=C, C2=C2)
for name, ms in groups.items():
    ms = [m for m in ms if all(m in scores[a] for a in ('Z', C)) and m in scores['F']]
    rr = {arm: P.rr(arm, ms)[0] for arm in ('Z', C, 'F')}
    has_c2 = all(m in scores[C2] for m in ms)
    if has_c2:
        rr[C2] = P.rr(C2, ms)[0]
    out[name] = dict(n=len(ms), mrr={k: round(float(v.mean()), 4) for k, v in rr.items()},
                     C_minus_Z=ev.boot_diff(rr[C], rr['Z']), C_minus_F=ev.boot_diff(rr[C], rr['F']),
                     C2_minus_C=ev.boot_diff(rr[C2], rr[C]) if has_c2 else None)
    d = out[name]
    print(f"{name:20s} n {d['n']:3d} | MRR {d['mrr']} | C-Z {d['C_minus_Z']['delta']:+.4f} "
          f"[{d['C_minus_Z']['ci95'][0]:+.4f}, {d['C_minus_Z']['ci95'][1]:+.4f}] | C-F {d['C_minus_F']['delta']:+.4f} "
          f"[{d['C_minus_F']['ci95'][0]:+.4f}, {d['C_minus_F']['ci95'][1]:+.4f}]"
          + (f" | C2-C {d['C2_minus_C']['delta']:+.4f}" if has_c2 else ''))
(ev.RES / 'informative_cis.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

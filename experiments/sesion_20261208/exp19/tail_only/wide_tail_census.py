"""Census of tail-only sources on the 294 native 0.531 replays (rypar/ciead/myco).

Ranks are 1..25 (0 = absent from top 25). Sources:
  exp64/paired.csv : baseline_rank (.531) and exp19_rank (Exp19 head+tail)
  exp23/*_pairs.csv: Exp19 tail rules (head+tail policy; used for tail-only rescues)
  exp79/paired.csv : RRC2+ICEBERG tail on top of Exp64 arm 2 (actual and donor), ICEBERG-only tail
"""
import csv, json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows64 = {r['mid']: r for r in csv.DictReader(open(ROOT / 'exp64/paired.csv', encoding='utf-8'))}
rows79 = {r['molecule_id']: r for r in csv.DictReader(open(ROOT / 'exp79/paired.csv', encoding='utf-8'))}
out = {'n64': len(rows64), 'n79': len(rows79), 'panels79': sorted({r['panel'] for r in rows79.values()})}

def rr(x):
    x = int(float(x)) if x not in ('', None) else 0
    return 1 / x if x else 0.0

# Exp19 tail-only effect = entries absent in .531 that appear in exp19 at rank >= 23 while the
# .531 rank of the answer is 0 (tail additions only add absent identities at the end).
res = defaultdict(lambda: defaultdict(int))
names = defaultdict(list)
for mid, r in rows64.items():
    p = r['panel']; b = int(r['baseline_rank']); e = int(r['exp19_rank'])
    res[p]['n'] += 1
    res[p]['base_miss'] += b == 0
    if b == 0 and e >= 23:
        res[p]['exp19_tail_rescue'] += 1; names['exp19_tail'].append(r['name'])
    if b >= 23 and e == 0:
        res[p]['exp19_tail_loss'] += 1
out['exp19_tail_from_exp64'] = {k: dict(v) for k, v in res.items()}

res = defaultdict(lambda: defaultdict(int))
for mid, r in rows79.items():
    p = r['panel']; b = int(r['base'] or 0)
    res[p]['n'] += 1
    for arm in ('actual_tail', 'donor_tail', 'ice_only'):
        a = int(r[arm] or 0)
        if b == 0 and a:
            res[p][arm + '_rescue'] += 1; names[arm].append(f"{p}:{r['name']}@{a}")
        if b and not a:
            res[p][arm + '_loss'] += 1; names[arm + '_loss'].append(f"{p}:{r['name']}@{b}")
        if b and a and a != b:
            res[p][arm + '_moved'] += 1
        res[p][arm + '_dmrr_sum'] += rr(a) - rr(b)
    res[p]['coverage_' + r['coverage']] += 1
out['exp79_vs_exp64arm2'] = {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                             for k, v in res.items()}
out['names'] = names
print(json.dumps(out, indent=1, ensure_ascii=False))

"""Head-change events in the 294 replays: who changed first place and was it right?"""
import csv, json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(ROOT / 'exp64/paired.csv', encoding='utf-8')))
arms = ['exp19_rank', 'actual_frnet_rank', 'actual_frnet_ice_tail_rank', 'donor_frnet_ice_tail_rank']
out = {}
for arm in arms:
    c = Counter()
    for r in rows:
        b, a = int(r['baseline_rank']), int(r[arm])
        if b == 1 and a != 1: c['first_lost'] += 1
        if b != 1 and a == 1: c['first_gained'] += 1
        if b == 0 and a: c['rescued'] += 1
        if b and not a: c['lost_top25'] += 1
    out[arm] = dict(c)
# Exp64 arm2 head events not explained by FRNet alone = Exp19 fallback heads
fb = Counter(); detail = []
for r in rows:
    f, e = int(r['actual_frnet_rank']), int(r['actual_frnet_ice_tail_rank'])
    if (f == 1) != (e == 1):
        kind = 'fallback_gain' if e == 1 else 'fallback_loss'
        fb[(r['panel'], kind)] += 1
        detail.append((r['panel'], r['name'], int(r['baseline_rank']), f, e))
out['exp19_fallback_heads_over_frnet'] = {f'{p}:{k}': v for (p, k), v in fb.items()}
out['detail'] = detail
print(json.dumps(out, indent=1, ensure_ascii=False))
(Path(__file__).with_name('head_events.json')).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')

"""Merge identities of every earlier frozen panel into one exclusion file with a 'key' field."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ['exp03/panel/labels.json', 'exp03/panel/ciead/labels.json', 'exp03/panel/lichen_esters/labels.json',
         'exp03/panel/reserve_shortlist/labels.json', 'exp07/myco_panel/labels.json', 'exp29/labels.json',
         'exp40/labels.json', 'exp72/acantha_positive/custody/labels.json']
keys, per = set(), {}
for f in FILES:
    rows = json.loads((ROOT / f).read_text(encoding='utf-8'))
    if isinstance(rows, dict):
        rows = rows.get('labels') or rows.get('molecules') or list(rows.values())
    got = set()
    for r in rows:
        k = r.get('key') or r.get('truth_metric_key') or r.get('metric_key')
        if k:
            got.add(k)
    per[f] = (len(rows), len(got))
    keys |= got
out = Path(__file__).with_name('prior_panels_exclusion.json')
out.write_text(json.dumps([{'key': k} for k in sorted(keys)]), encoding='utf-8')
print(per, len(keys))

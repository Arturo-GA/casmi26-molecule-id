"""EXP100c: pod queue extension while the PC is off.
- run100_novt.ipynb (queued 2nd on the pod) becomes VT-undone AND STRAT off, so it pairs with the 3rd run;
- run100_nostrat.ipynb (3rd, run by run_pod2.sh): the 0.532 replay with STRAT off (what 59681180 / 59681173 carry);
- labels607.json: truth keys + panel group for the 607 queries, for ana_pod.py.
STRAT effect on the 0.532 = nostrat vs base; VT effect on top of the current submission = novt(+nostrat) vs nostrat."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def nostrat(src, dst):
    s = (HERE / src).read_text(encoding='utf-8')
    nb = json.loads(s)
    n = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        t = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if '\nSTRAT_ON = True\n' in t:
            c['source'] = t.replace('\nSTRAT_ON = True\n', '\nSTRAT_ON = False\n'); n += 1
    assert n == 1, n
    (HERE / dst).write_text(json.dumps(nb), encoding='utf-8')
    print(dst, 'STRAT_ON=False')


nostrat('run100_novt.ipynb', 'pod2/run100_novt.ipynb')
nostrat('run100.ipynb', 'pod2/run100_nostrat.ipynb')
SETS = {'rypar': ('exp03/panel', 'p294'), 'ciead': ('exp03/panel/ciead', 'p294'), 'myco': ('exp07/myco_panel', 'p294'),
        'mfsa': ('exp29', 'p63'), 'mycoext': ('exp83/panel', 'p63'), 'np250': ('exp92', 'np250')}
lab = {}
for name, (d, g) in SETS.items():
    for r in json.loads((ROOT / d / 'labels.json').read_bytes()):
        lab[str(r['molecule_id'])] = [r['truth_metric_key'], g, name]
print(len(lab), {g: sum(v[1] == g for v in lab.values()) for g in ('p294', 'p63', 'np250')})
(HERE / 'pod2/labels607.json').write_text(json.dumps(lab))

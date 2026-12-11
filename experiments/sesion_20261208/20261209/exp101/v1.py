"""EXP101 V-1: offline re-merge of the virtual NP tier (VT) from the replay's channel records (exp100/out/w_base/vt_lists.json)
on the 0.532 lists before VT, with stronger rules. Only a volume/sanity check: the panels contradict the LB on VT
(removing VT: panels +0.025, LB -0.049), so the LB decides. Reports, per rule: molecules changed vs the base rule,
VT candidates placed at rank 1 / 2-5 / 6-25, and panel MRR (for reference only)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, r'C:\Users\MSI\AppData\Local\Temp\claude\s\265657665645\scratchpad')
import vt_core  # noqa: E402
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
R = json.loads((W / 'vt_lists.json').read_text())
sub = pd.read_csv(W / 'submission_before_vt.csv', dtype=str, keep_default_na=False)
lm = pd.read_parquet(W / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
pr = dict(pd.read_csv(W / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
cur = dict(pd.read_csv(W / 'submission_pre_uniq.csv', dtype=str, keep_default_na=False).values)
te = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet', columns=['molecule_id', 'ionization_mode'])
po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
same = lambda a, b: a.split(';')[0] == b.split(';')[0]  # noqa: E731
rest = {str(m) for m, x in zip(sub.molecule_id, sub.smiles) if not lm.get(m, 0.0) >= 0.825 and same(pr.get(m, x), cur.get(m, x)) and bool(po.get(m, False))}
BASE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'fill': [3, 8], 'cmp1': True}
RULES = {
    'base': (BASE, 'notrestpos'),
    'c05': (dict(BASE, c=0.5, c1=1.0), 'notrestpos'),
    'c0': (dict(BASE, c=0.0, c1=0.5), 'notrestpos'),
    'k2': (dict(BASE, kmax=2), 'notrestpos'),
    'fill12': (dict(BASE, fill=[3, 12]), 'notrestpos'),
    'fill2_8': (dict(BASE, fill=[2, 8]), 'notrestpos'),
    'all': (BASE, None),
    'c05_k2_f12': (dict(BASE, c=0.5, c1=1.0, kmax=2, fill=[3, 12]), 'notrestpos'),
}
print('stratum notrestpos', len(set(sub.molecule_id) - rest), 'of', len(sub), '| VT records', len(R))
base_lists = None
for name, (rule, st) in RULES.items():
    out = {}
    for m, x in zip(sub.molecule_id, sub.smiles):
        L = [t for t in x.split(';') if t][:25]; d = R.get(str(m))
        if d is None or (st == 'notrestpos' and str(m) in rest):
            out[m] = L; continue
        out[m] = vt_core.merge(L, d, rule)
    if base_lists is None:
        base_lists = out
    ch = sum(out[m] != base_lists[m] for m in out)
    f1 = sum(out[m][:1] != base_lists[m][:1] for m in out)
    res = {}
    for g in ('p294', 'np250', 'p63'):
        ms = [m for m in out if m in p7.LAB and p7.LAB[m][1] == g]
        res[g] = round(float(np.mean([p7.rr([p7.mk(s) for s in out[m]], p7.LAB[m][0]) for m in ms])), 4)
    print(f'{name:12s} changed vs base {ch:4d} rank1 changed {f1:3d} | panel {res}', flush=True)

"""EXP97: metric accounting. Duplicate InChIKey14 (metric key) within lists, short lists, invalid SMILES;
dedup simulation (first occurrence kept); omissions by adduct on the 357."""
import json, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import pandas as pd
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

key = lru_cache(None)(lambda s: metric_key(s) if s else None)
PANELS = {'rypar': ('exp03/panel', 'exp03/base531/results/replay_ranked.csv'),
          'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results/replay_ranked.csv'),
          'myco': ('exp07/myco_panel', 'exp07/base531/results/replay_ranked.csv')}


def safe(s):
    try:
        return key(s)
    except Exception:  # noqa: BLE001
        return None


def audit(lists, labels=None):
    st = Counter()
    rr0 = rr1 = 0.0
    for mid, ss in lists.items():
        ss = [s for s in ss.split(';') if s]
        ks = [safe(s) for s in ss]
        st['lists'] += 1
        st['short<25'] += len(ss) < 25
        st['invalid'] += sum(k is None for k in ks)
        dup = len(ks[:25]) - len(set(k for k in ks[:25] if k))
        st['lists_with_dup'] += dup > 0
        st['dup_slots'] += dup
        if labels and mid in labels:
            t = labels[mid]
            r0 = ks[:25].index(t) + 1 if t in ks[:25] else 0
            seen, dd = [], []
            for k in ks:
                if k and k not in seen:
                    seen.append(k)
            r1 = seen[:25].index(t) + 1 if t in seen[:25] else 0
            rr0 += 1 / r0 if r0 else 0
            rr1 += 1 / r1 if r1 else 0
            st['truth_rank_improved'] += (r1 and (not r0 or r1 < r0))
    if labels:
        st['mrr_before'] = round(rr0 / st['lists'], 5)
        st['mrr_dedup'] = round(rr1 / st['lists'], 5)
    return dict(st)


res = {'rdkit': rdBase.rdkitVersion}
sub = pd.read_csv(ROOT / 'baseline/team_control_0531/visible/submission.csv', dtype=str, keep_default_na=False) if (ROOT / 'baseline/team_control_0531/visible/submission.csv').exists() else None
if sub is not None:
    res['test_0531'] = audit(dict(zip(sub.molecule_id, sub.smiles)))
allq = []
for name, (pdir, rp) in PANELS.items():
    b = pd.read_csv(ROOT / rp, dtype=str, keep_default_na=False)
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / pdir / 'labels.json').read_bytes())}
    res[name] = audit(dict(zip(b.molecule_id, b.smiles)), lab)
    q = pd.read_parquet(ROOT / pdir / 'blind/casmi_blind_panel.parquet', columns=['molecule_id', 'adduct'])
    allq.append((q, b, lab))
P = ROOT / 'exp87/p63_out/submission_base0531.csv'
b = pd.read_csv(P, dtype=str, keep_default_na=False)
for nm, lf in (('mfsa', 'exp29/labels.json'), ('mycoext', 'exp83/panel/labels.json')):
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / lf).read_bytes())}
    bb = b[b.molecule_id.isin(lab)]
    res[nm] = audit(dict(zip(bb.molecule_id, bb.smiles)), lab)
    q = pd.read_parquet(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet', columns=['molecule_id', 'adduct'])
    allq.append((q[q.molecule_id.isin(lab)], bb, lab))
NP = ROOT / 'exp92/np_out/submission_base0531.csv'
if NP.exists():
    b = pd.read_csv(NP, dtype=str, keep_default_na=False)
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / 'exp92/labels.json').read_bytes())}
    res['np250'] = audit(dict(zip(b.molecule_id, b.smiles)), lab)
# omissions by adduct set
rows = []
for q, b, lab in allq:
    ad = q.groupby('molecule_id').adduct.apply(lambda s: '|'.join(sorted(set(s))))
    for mid, ss in zip(b.molecule_id, b.smiles):
        ks = [safe(s) for s in ss.split(';')[:25]]
        rows.append(dict(mid=mid, adducts=ad.get(mid, ''), hit=lab.get(mid) in ks))
A = pd.DataFrame(rows)
A['single'] = A.adducts.str.split('|')
E = A.explode('single')
res['by_adduct'] = E.groupby('single').hit.agg(['count', 'sum']).rename(columns={'sum': 'hits'}).assign(miss=lambda d: d['count'] - d.hits).to_dict('index')
(Path(__file__).parent / 'audit.json').write_text(json.dumps(res, indent=1, default=int))
print(json.dumps(res, indent=1, default=int))


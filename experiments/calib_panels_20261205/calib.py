"""CALIB_PANELS_20261205: cross the recorded offline predictions with the paired leaderboard deltas (see PROTOCOL.txt).

Inputs (this folder):
  lb_pairs.csv     one row per leaderboard pair; only rows with counts == 'yes' enter the calibration
  predictions.csv  one row per (layer, panel, stratum) prediction found in the records, with before_lb yes/no
Outputs: results/calibration_table.csv, results/panel_summary.csv, results/summary.json (and a printed matrix).

Categories (fixed in PROTOCOL.txt before crossing):
  leaderboard  pierde if delta <= -0.004, gana if >= +0.004, neutro otherwise
  prediction   gana if the CI95 lies above 0 (no CI: delta >= +0.004), pierde if below 0 (no CI: delta <= -0.004),
               neutro otherwise; rows with pred_override set use that category (qualitative statements)
Gate candidate: >= 4 layers with a prior prediction, 0 false positives (pred gana, leaderboard pierde), >= 75 % of
categories right.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)


def lb_cat(d):
    return 'pierde' if d <= -0.004 + 1e-12 else ('gana' if d >= 0.004 - 1e-12 else 'neutro')


def pred_cat(r):
    if isinstance(r.get('pred_override'), str) and r['pred_override'].strip():
        return r['pred_override'].strip()
    lo, hi, d = r.get('ci_lo'), r.get('ci_hi'), r['delta']
    has_ci = not (lo is None or hi is None or (isinstance(lo, float) and math.isnan(lo))
                  or (isinstance(hi, float) and math.isnan(hi)))
    if has_ci:
        return 'gana' if lo > 0 else ('pierde' if hi < 0 else 'neutro')
    return 'gana' if d >= 0.004 - 1e-12 else ('pierde' if d <= -0.004 + 1e-12 else 'neutro')


lb = pd.read_csv(HERE / 'lb_pairs.csv', dtype=str)
lb = lb[lb['counts'] == 'yes'].copy()
lb['delta'] = lb['delta'].astype(float)
lb['lb_cat'] = lb['delta'].map(lb_cat)
assert (lb['lb_cat'] == lb['lb_category']).all(), lb[lb['lb_cat'] != lb['lb_category']]

pr = pd.read_csv(HERE / 'predictions.csv')
for c in ('delta', 'ci_lo', 'ci_hi'):
    pr[c] = pd.to_numeric(pr[c], errors='coerce')
pr['pred_cat'] = [pred_cat(r) for r in pr.to_dict('records')]
unknown = set(pr['layer']) - set(lb['layer'])
assert not unknown, f'predictions for layers not in lb_pairs: {unknown}'

t = pr.merge(lb[['layer', 'delta', 'lb_cat']].rename(columns={'delta': 'lb_delta'}), on='layer', how='left')
t['prior'] = t['before_lb'].str.lower().eq('yes')
t['right'] = t['pred_cat'] == t['lb_cat']
t['false_pos'] = (t['pred_cat'] == 'gana') & (t['lb_cat'] == 'pierde')
t.to_csv(OUT / 'calibration_table.csv', index=False)

rows = []
for (panel, stratum), g in t[t['prior']].groupby(['panel', 'stratum'], dropna=False):
    g = g.drop_duplicates('layer', keep='first')
    n = len(g)
    rows.append(dict(panel=panel, stratum=stratum, n_layers=n, false_pos=int(g['false_pos'].sum()),
                     right=int(g['right'].sum()), accuracy=round(g['right'].mean(), 3) if n else None,
                     layers=';'.join(f"{a}:{p}/{l}" for a, p, l in zip(g['layer'], g['pred_cat'], g['lb_cat'])),
                     gate_candidate=bool(n >= 4 and g['false_pos'].sum() == 0 and g['right'].mean() >= 0.75)))
ps = pd.DataFrame(rows).sort_values(['n_layers', 'panel'], ascending=[False, True])
ps.to_csv(OUT / 'panel_summary.csv', index=False)

# family level: one main row per (panel, layer), as the panel was used at the time
fam = []
pm = t[t['prior'] & t['main'].eq('yes')]
dup = pm.duplicated(['panel', 'layer'], keep=False)
assert not dup.any(), pm[dup][['panel', 'layer']]
for panel, g in pm.groupby('panel'):
    n = len(g)
    fam.append(dict(panel=panel, n_layers=n, false_pos=int(g['false_pos'].sum()), right=int(g['right'].sum()),
                    accuracy=round(g['right'].mean(), 3),
                    layers=';'.join(f"{a}:{p}/{l}" for a, p, l in zip(g['layer'], g['pred_cat'], g['lb_cat'])),
                    gate_candidate=bool(n >= 4 and g['false_pos'].sum() == 0 and g['right'].mean() >= 0.75)))
fs = pd.DataFrame(fam).sort_values('n_layers', ascending=False)
fs.to_csv(OUT / 'family_summary.csv', index=False)
# trivial reference predictors over the counted layers
trivial = {k: dict(right=int((lb['lb_cat'] == k).sum()), n=int(len(lb))) for k in ('pierde', 'neutro', 'gana')}

base = lb['lb_cat'].value_counts().to_dict()
summary = dict(
    n_layers_counted=int(len(lb)), lb_categories=base,
    layers_with_any_prior_prediction=int(t[t['prior']]['layer'].nunique()),
    layers_without_prior_prediction=sorted(set(lb['layer']) - set(t[t['prior']]['layer'])),
    prior_predictions=int(t['prior'].sum()), retrospective_predictions=int((~t['prior']).sum()),
    prior_false_positives=int(t[t['prior']]['false_pos'].sum()),
    prior_pred_categories=t[t['prior']]['pred_cat'].value_counts().to_dict(),
    gate_candidates=ps[ps['gate_candidate']][['panel', 'stratum']].to_dict('records'),
    gate_candidate_families=fs[fs['gate_candidate']]['panel'].tolist(),
    trivial_constant_predictors=trivial,
)
json.dump(summary, open(OUT / 'summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 120)
print('LEADERBOARD (counted layers):', base)
print(lb[['layer', 'delta', 'lb_cat']].to_string(index=False))
print('\nPRIOR PREDICTIONS:')
print(t[t['prior']][['layer', 'panel', 'stratum', 'delta', 'ci_lo', 'ci_hi', 'pred_cat', 'lb_delta', 'lb_cat',
                      'false_pos']].to_string(index=False))
print('\nPANELS (panel, stratum):')
print(ps.to_string(index=False))
print('\nFAMILIES (main row per layer):')
print(fs.to_string(index=False))
print('\nSUMMARY:', json.dumps(summary, ensure_ascii=False))

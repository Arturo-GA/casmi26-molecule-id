"""sigbench_20261202: honest base ranker (LightGBM lambdarank, identity-fold CV on F1+F2, applied to P)."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import bench as B

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()
q, c, feats = B.load()
print('queries', len(q), 'cands', len(c), 'features', len(feats))
print(q.groupby(['panel', 'scenario']).agg(n=('qid', 'size'), truth_in=('truth_in', 'mean'), n_cand=('n_cand', 'median'),
                                         n_spec=('n_spec', 'median')).round(3))
base = B.base_scores(q, c, feats, seeds=(0, 1), rounds=400)
print(f'base done {time.time() - t0:.0f}s')
tabs = {'base': B.mrr_table(q, c, base)}
for f in ['fz', 'ap', 'lib_max', 'fr_int', 'fp_ll', 'sf_int']:
    tabs[f] = B.mrr_table(q, c, c[f].values)
T = pd.concat({k: v['mrr'] for k, v in tabs.items()}, axis=1).round(4)
T['n'] = tabs['base']['n'].astype(int)
print(T.to_string())
# truth rank distribution under the base
rk = pd.DataFrame({'qid': c.qid, 's': base, 't': c.is_truth})
tmax = rk[rk.t].groupby('qid').s.max()
rk = rk.join(tmax.rename('ts'), on='qid')
rank = ((rk.s > rk.ts) | ((rk.s == rk.ts) & ~rk.t)).groupby(rk.qid).sum() + 1
qq = q.set_index('qid').join(rank.rename('rank'))
summ = qq.groupby(['panel', 'scenario']).apply(lambda d: pd.Series({
    'top1': float((d['rank'] == 1).mean()), 'top10': float((d['rank'] <= 10).mean()),
    'top25': float((d['rank'] <= 25).mean()), 'top50': float((d['rank'] <= 50).mean()),
    'absent': float(d['rank'].isna().mean())}))
print(summ.round(3).to_string())
json.dump({'mrr': T.reset_index().astype({'panel': str, 'scenario': str}).to_dict('records'),
           'ranks': summ.reset_index().to_dict('records'), 'seconds': time.time() - t0},
          open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)

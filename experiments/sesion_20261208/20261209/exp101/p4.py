"""EXP101 P-4: C2 (neural rank-1 swap, cell 40) filtered by FRNet-4. Where C2 fired, keep the swap only when the FRNet
mean logit of the challenger beats the incumbent's; otherwise put the incumbent back. Arms per base list (on = 0.531
lists with STRAT, off = P-1 lists): as is, no C2 at all, FRNet-filtered C2 (actual spectrum) and the donor-spectrum
control; each also with the popularity prior on ranks 2-25 (w=0.3). Logits from exp101/p5_logits.pkl."""
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp100'))
import p1  # noqa: E402
import h3b  # noqa: E402

cache = pickle.loads((HERE / 'p5_logits.pkl').read_bytes())
pop = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                  usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
rows, fired = [], []
for name, (ld, d, g) in p1.SETS.items():
    bef = p1.rd(d, 'replay_before_rank1.csv') or p1.rd(d, 'submission_pre_c2probe.csv')
    if bef is None:
        continue
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
    fin = p1.rd(d, 'replay_ranked.csv') or p1.rd(d, 'submission_base0531.csv')
    pre = p1.rd(d, 'submission_pre_strat.csv')
    for m, t in lab.items():
        if m not in fin or m not in cache:
            continue
        F = fin[m].split(';')[:25]; B = bef[m].split(';'); P = pre[m].split(';')
        fire = F[0] != B[0]
        rec = dict(group=g, mid=m, fired=fire)
        for base, inc_list in (('on', B), ('off', P)):
            withc2 = [F[0]] + [x for x in inc_list if x != F[0]] if fire else list(inc_list)
            arms = {'c2': withc2[:25], 'noc2': list(inc_list)[:25]}
            for arm in ('actual', 'donor'):
                lc, li = cache[m][arm].get(F[0], np.nan), cache[m][arm].get(inc_list[0], np.nan)
                keep = (not fire) or (np.isfinite(lc) and np.isfinite(li) and lc > li) or not (np.isfinite(lc) and np.isfinite(li))
                arms['filt_' + arm] = arms['c2'] if keep else arms['noc2']
                if fire and arm == 'actual' and base == 'off':
                    fired.append(dict(group=g, mid=m, keep=bool(keep), chall_true=p1.mk(F[0]) == t, inc_true=p1.mk(inc_list[0]) == t))
            for a, S in arms.items():
                K = [p1.mk(s) for s in S]
                rr = lambda kk: 1 / (kk.index(t) + 1) if t in kk else 0.0  # noqa: E731
                rec[f'{base}_{a}'] = rr(K)
                rec[f'{base}_{a}_p'] = rr(h3b.rerank(K, [pop.get(k, np.nan) for k in K], 0.3))
        rows.append(rec)
X = pd.DataFrame(rows)
X.to_csv(HERE / 'p4_rows.csv', index=False)
Fd = pd.DataFrame(fired)
rng = np.random.default_rng(9001)
res = {'fired': Fd.groupby('group').agg(n=('mid', 'size'), kept=('keep', 'sum'), chall_true=('chall_true', 'sum'),
                                         inc_true=('inc_true', 'sum')).to_dict('index')}
for g, x in X.groupby('group'):
    r = {'n': len(x)}
    for base in ('on', 'off'):
        for suf in ('', '_p'):
            ref = f'{base}_c2{suf}'
            r[ref] = round(x[ref].mean(), 4)
            for a in ('noc2', 'filt_actual', 'filt_donor'):
                c = f'{base}_{a}{suf}'
                dd = (x[c] - x[ref]).to_numpy()
                bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
                r[c] = dict(d=round(dd.mean(), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                            top1_gained=int(((x[c] == 1) & (x[ref] < 1)).sum()), top1_lost=int(((x[c] < 1) & (x[ref] == 1)).sum()))
    res[g] = r
(HERE / 'p4.json').write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res['fired'], indent=1, default=str))
for g in ('p294', 'np250'):
    for k, v in res[g].items():
        if isinstance(v, dict):
            print(g, k, v)

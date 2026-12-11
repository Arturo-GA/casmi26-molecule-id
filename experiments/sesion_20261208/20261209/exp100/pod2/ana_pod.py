"""EXP100c analysis on the pod (no PC needed). For each run dir /root/run/w_<tag> and every list CSV with >= 600
answers: MRR@25 per panel group (p294, np250, p63), the same list with the popularity prior on ranks 2-25 (w=0.3,
rank 1 kept), and paired deltas with bootstrap CI and first places gained/lost for:
  prior vs list (every file of every run); nostrat vs base; novt(+nostrat) vs nostrat; novt(+nostrat) vs base
(same file name). Writes /root/run/ana/ana.json, ana.txt (also copied to /tmp/pub)."""
import glob, json, os, sys
import numpy as np
import pandas as pd

R = '/root/run'
sys.path.insert(0, f'{R}/pod2')
from metric_key import metric_key  # noqa: E402

LAB = json.load(open(f'{R}/pod2/labels607.json'))
pp = glob.glob('/kaggle/input/**/pool_popularity.csv', recursive=True)
POP = pd.read_csv(pp[0], usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
_mk = {}


def mk(s):
    if s not in _mk:
        try:
            _mk[s] = metric_key(s)
        except Exception:  # noqa: BLE001
            _mk[s] = None
    return _mk[s]


def rerank(ks, w=0.3):
    v = np.array([POP.get(k, np.nan) if k else np.nan for k in ks], dtype=float)
    if np.isfinite(v).sum() < 2:
        return ks
    v[~np.isfinite(v)] = np.nanmin(v[np.isfinite(v)])
    sd = v.std()
    z = (v - v.mean()) / sd if sd > 1e-9 else np.zeros(len(ks))
    sc = -np.log1p(np.arange(len(ks))) + w * z
    return [ks[0]] + [ks[i] for i in 1 + np.argsort(-sc[1:], kind='stable')]


def rr(ks, t):
    return 1 / (ks.index(t) + 1) if t in ks else 0.0


def load(p):
    try:
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
    except Exception:  # noqa: BLE001
        return None
    if d.shape[1] < 2 or len(d) < 600 or d.columns[0] != 'molecule_id':
        return None
    out = {}
    for m, s in d.iloc[:, :2].values:
        if m in LAB:
            k = [mk(x) for x in str(s).split(';')[:25]]
            out[m] = (rr(k, LAB[m][0]), rr(rerank(k), LAB[m][0]))
    return out if len(out) >= 600 else None


def stat(a, b, rng):
    ms = sorted(set(a) & set(b))
    res = {}
    for g in ('p294', 'np250', 'p63'):
        mm = [m for m in ms if LAB[m][1] == g]
        if not mm:
            continue
        x = np.array([a[m] for m in mm]); y = np.array([b[m] for m in mm]); d = y - x
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[g] = dict(n=len(mm), ref=round(float(x.mean()), 4), new=round(float(y.mean()), 4), d=round(float(d.mean()), 4),
                      ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                      gained=int(((y == 1) & (x < 1)).sum()), lost=int(((x == 1) & (y < 1)).sum()))
    return res


rng = np.random.default_rng(9001)
runs = {}
for wd in sorted(glob.glob(f'{R}/w_*')):
    tag = os.path.basename(wd)[2:]
    for p in sorted(glob.glob(f'{wd}/*.csv')):
        L = load(p)
        if L:
            runs.setdefault(tag, {})[os.path.basename(p)] = L
out = {'files': {t: sorted(v) for t, v in runs.items()}, 'prior': {}, 'pairs': {}}
lines = []
for t, F in runs.items():
    for f, L in F.items():
        a = {m: v[0] for m, v in L.items()}; b = {m: v[1] for m, v in L.items()}
        s = stat(a, b, rng)
        out['prior'][f'{t}/{f}'] = s
        lines.append(f'PRIOR {t}/{f}: ' + ' | '.join(f"{g} {v['ref']}->{v['new']} d={v['d']:+.4f} {v['ci']} +{v['gained']}/-{v['lost']}" for g, v in s.items()))
for ra, rb in (('base', 'nostrat'), ('nostrat', 'novt'), ('base', 'novt')):
    if ra in runs and rb in runs:
        for f in sorted(set(runs[ra]) & set(runs[rb])):
            for j, lab in ((0, ''), (1, '+prior')):
                a = {m: v[j] for m, v in runs[ra][f].items()}; b = {m: v[j] for m, v in runs[rb][f].items()}
                s = stat(a, b, rng)
                out['pairs'][f'{rb}-vs-{ra}/{f}{lab}'] = s
                lines.append(f'PAIR {rb} vs {ra} {f}{lab}: ' + ' | '.join(f"{g} {v['ref']}->{v['new']} d={v['d']:+.4f} {v['ci']} +{v['gained']}/-{v['lost']}" for g, v in s.items()))
os.makedirs(f'{R}/ana', exist_ok=True)
json.dump(out, open(f'{R}/ana/ana.json', 'w'), indent=1)
open(f'{R}/ana/ana.txt', 'w').write('\n'.join(lines) + '\n')
os.system(f'cp {R}/ana/ana.txt {R}/ana/ana.json /tmp/pub/')
print('\n'.join(lines))

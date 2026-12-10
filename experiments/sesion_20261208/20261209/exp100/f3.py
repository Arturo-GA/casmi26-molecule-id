"""EXP100 F-3: our FRNet seed ensemble (public fr_model.pt + 3 seeds trained without the 357 and the 250) as a 13th column
of cosmorin's Iter17 fusion (ranks 2-25, KEEP1, library shield), on the 607-panel replay.

Inputs (from the RunPod replay, exp100/out/): neon17_dump.pkl (the 12 self columns, jn4 cache, top-25, valid masks and
fusion constants exactly as Iter17 used them), submission_pre_neon17.csv (0.531), submission_base0531.csv (0.532 here).
1. Parity: the fusion re-implemented here (z-score, RRF k=4, -log(1+i) + w_log*sig, KEEP1) must reproduce the 0.532 lists.
2. FRNet-4 mean logit on each active list's top 25: actual spectra and donor spectra (another query of the same panel
   group, nearest precursor, shifted to this precursor), as in F-1.
3. Arms: the FRNet column added to the self block with weight W (primary 0.15; 0.10 and 0.25 reported) and to the RRF
   matrix. Rank 1 never moves (KEEP1), so lost first places are 0 by construction; checked anyway.
Criterion (fixed before the run): 0 lost first places and dMRR > 0 with bootstrap 95% CI > 0 on both the 357 and the
250, actual arm; donor arm must not show a similar gain.
Output: exp100/f3.json, exp100/f3_rows.csv."""
import json, pickle, random, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'out'
sys.path.insert(0, str(ROOT / 'exp53'))
import replicate as R  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
key = lru_cache(maxsize=None)(metric_key)
torch.set_num_threads(14)
SC, FF, NETS, CFG = R.notebook_functions()
md = sys.modules['fr3to25_model']
for p in sorted((ROOT / 'exp94/models').glob('s*.pt')):
    ck = torch.load(p, map_location='cpu', weights_only=True)
    a = ck['args']
    net = md.FRNet(d=int(a['d']), layers=int(a['layers']), no_frag=bool(a['no_frag']))
    net.load_state_dict(ck['state']); net.eval()
    NETS.append(net)
assert len(NETS) == 4, len(NETS)
WS = [0.10, 0.15, 0.25]
LABELS = {'exp03/panel/labels.json': 'p357', 'exp03/panel/ciead/labels.json': 'p357', 'exp07/myco_panel/labels.json': 'p357',
          'exp29/labels.json': 'p357', 'exp83/panel/labels.json': 'p357', 'exp92/labels.json': 'np250'}


def z(v, valid=None):
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v) if valid is None else (np.isfinite(v) & np.asarray(valid, dtype=bool))
    out = np.zeros(len(v))
    if ok.sum() < 2:
        return out
    sd = float(v[ok].std())
    if sd < 1e-8:
        return out
    out[ok] = (v[ok] - v[ok].mean()) / sd
    return out


def rrf(mat, valid, k=4.0):
    K, M = mat.shape
    o_ = np.zeros(K)
    for j in range(M):
        o = np.argsort(-mat[:, j], kind='stable')
        rk = np.empty(K); rk[o] = np.arange(K)
        o_ += 1.0 / (k + rk)
    return z(o_, valid)


def zdict(cands, d):
    if not d:
        return None
    vals = np.array([float(d[s]) if s in d and d[s] is not None and np.isfinite(float(d[s])) else np.nan for s in cands])
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        return None
    sd = float(vals[ok].std())
    out = np.zeros(len(cands))
    if sd < 1e-8:
        return out
    out[ok] = (vals[ok] - vals[ok].mean()) / sd
    return out


def fuse(D, mid, extra=None, w_extra=0.0):
    top = D['top25'][mid]; K = len(top); valid = D['valid'][mid]
    names = list(D['model_names']); w = dict(D['norm_w'])
    cols = [np.asarray(D['model_scores'][n][mid], dtype=np.float64) for n in names]
    if extra is not None:
        cols.append(extra); names.append('_fr'); w['_fr'] = w_extra
        tot = sum(w[n] for n in names); w = {n: w[n] / tot for n in names}
    comb = sum(w[n] * c for n, c in zip(names, cols))
    sig_self = z(comb, valid)
    jc, jl, jw = [], np.zeros(K), 0.0
    for k_, wk in D['jn4_weights']:
        zj = zdict(top, (D['jn4'].get(k_) or {}).get(mid))
        if zj is not None:
            jc.append(zj); jl += wk * zj; jw += wk
    if jw > 0 and D['alpha_jn'] > 0:
        lin = (1 - D['alpha_jn']) * sig_self + D['alpha_jn'] * z(jl / jw, valid)
        mat = np.stack(cols + jc, axis=1)
    else:
        lin = sig_self; mat = np.stack(cols, axis=1)
    zl = z(lin, valid)
    sig = z((1 - D['rrf_alpha']) * zl + D['rrf_alpha'] * rrf(mat, valid), valid) if D['rrf_alpha'] > 0 else zl
    sc = -np.log1p(np.arange(K)) + D['w_log'] * sig
    order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind='stable')])
    return [top[i] for i in order]


def fr_logits(ss, views):
    out = [[] for _ in NETS]
    for j in range(0, len(ss), 8):
        v, _, _ = SC['_f3_score_list'](FF, NETS, views, ss[j:j + 8])
        for k in range(len(NETS)):
            out[k].extend(float(x) if np.isfinite(x) else np.nan for x in v[k])
    with np.errstate(all='ignore'):
        return np.nanmean(np.array(out), axis=0)


def shift(views, dp):
    return [dict(x, mz=np.asarray(x['mz'], dtype=np.float64) + dp, precursor_mz=x.get('precursor_mz', 0) + dp) if 'precursor_mz' in x
            else dict(x, mz=np.asarray(x['mz'], dtype=np.float64) + dp) for x in views]


def rr(L, t):
    ks = [key(s) for s in L[:25]]
    return 1.0 / (ks.index(t) + 1) if t in ks else 0.0


def main():
    D = pickle.load(open(OUT / 'neon17_dump.pkl', 'rb'))
    s531 = pd.read_csv(OUT / 'submission_pre_neon17.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    s532 = pd.read_csv(OUT / 'submission_base0531.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    lab, grp = {}, {}
    for f, g in LABELS.items():
        for r in json.loads((ROOT / f).read_bytes()):
            lab[r['molecule_id']] = r['truth_metric_key']; grp[r['molecule_id']] = g
    panel = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet')
    points = SC['_f3_spectra'](panel)
    pm = panel.groupby('molecule_id').precursor_mz.first().astype(float)
    # parity of the re-implemented fusion against the 0.532 lists
    par = [fuse(D, m) == s532[m].split(';')[:len(D['top25'][m])] for m in D['active']]
    print('parity', sum(par), len(par), flush=True)
    rows = []
    for i, m in enumerate(sorted(D['active'])):
        if m not in lab:
            continue
        g = grp[m]
        peers = [x for x in pm.index if x != m and grp.get(x) == g]
        dn = min(peers, key=lambda x: abs(pm[x] - pm[m]))
        top = D['top25'][m]
        rec = dict(mid=m, group=g, truth=lab[m], rr531=rr(s531[m].split(';'), lab[m]), rr532=rr(s532[m].split(';'), lab[m]),
                   top1_531=key(s531[m].split(';')[0]), top1_532=key(s532[m].split(';')[0]))
        for arm, views in (('actual', points.get(m, [])), ('donor', shift(points.get(dn, []), pm[m] - pm[dn]))):
            col = fr_logits(top, views) if views else np.full(len(top), np.nan)
            colz = z(col, D['valid'][m])
            for w in WS:
                L = fuse(D, m, colz, w)
                rec[f'{arm}_w{w}'] = rr(L, lab[m]); rec[f'{arm}_w{w}_top1'] = key(L[0])
        rows.append(rec)
        if i % 25 == 0:
            print(i, flush=True)
    X = pd.DataFrame(rows)
    X.to_csv(HERE / 'f3_rows.csv', index=False)
    res = {'parity': [int(sum(par)), len(par)]}
    rng = np.random.default_rng(9001)
    for g, x in X.groupby('group'):
        r = {'n_active': len(x), 'mrr531_active': x.rr531.mean(), 'mrr532_active': x.rr532.mean()}
        for arm in ('actual', 'donor'):
            for w in WS:
                d = (x[f'{arm}_w{w}'] - x.rr532).to_numpy()
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                r[f'{arm}_w{w}'] = dict(dmrr=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                        up=int((d > 0).sum()), down=int((d < 0).sum()),
                                        lost_top1=int(((x.top1_532 == x.truth) & (x[f'{arm}_w{w}_top1'] != x.truth)).sum()))
        res[g] = r
    (HERE / 'f3.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()

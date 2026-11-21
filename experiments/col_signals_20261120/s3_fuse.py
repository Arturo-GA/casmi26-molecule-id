"""S3 fuse: increment of each under-used column group over the honest spectral scorer.

Weights of every combination are fitted on half A (scaffold hash) with a listwise softmax loss and all numbers
are reported on half B. np-examples are never used for fitting. Output: results/s3_metrics_<tag>.json
Usage: s3_fuse.py [tag]   (reads results/s3_pairs_<tag>.parquet, s3_queries_<tag>.parquet)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = Path(__file__).resolve().parent / 'results'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
GRP = ['PATTERN', 'ABS', 'RATIO', 'ENERGY', 'SHAPE', 'ISO']


def hsplit(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def ranks(score, qc, tr, nq):
    s = torch.as_tensor(score, device=DEV, dtype=torch.float64)
    ts = torch.zeros(nq, device=DEV, dtype=torch.float64)
    ts[qc[tr]] = s[tr]
    gt = torch.zeros(nq, device=DEV, dtype=torch.float64).index_add_(0, qc, (s > ts[qc] + 1e-9).double())
    eq = torch.zeros(nq, device=DEV, dtype=torch.float64).index_add_(0, qc, ((s - ts[qc]).abs() <= 1e-9).double())
    return (1 + gt + (eq - 1) / 2).cpu().numpy()


def fit_weights(F, qc, tr, nq):
    theta = torch.zeros(F.shape[1], device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=0.5, max_iter=200, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        s = (F * torch.exp(theta)).sum(1)
        mx = torch.full((nq,), -1e30, device=DEV).scatter_reduce(0, qc, s, reduce='amax', include_self=True)
        lse = torch.log(torch.zeros(nq, device=DEV).index_add_(0, qc, torch.exp(s - mx[qc]))) + mx
        loss = (lse.sum() - s[tr].sum()) / nq
        loss.backward()
        return loss

    opt.step(closure)
    return torch.exp(theta).detach().cpu().numpy(), float(closure().detach())


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else 'v2'
    df = pd.read_parquet(R / f's3_pairs_{tag}.parquet')
    qi = pd.read_parquet(R / f's3_queries_{tag}.parquet').set_index('q')
    qi = qi[qi.index.isin(df.q.unique())]
    qi['half'] = np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold])
    arms = [c for c in df.columns if c.startswith('SPEC_')]
    base = sys.argv[2] if len(sys.argv) > 2 else 'SPEC_A0'
    bn = base[5:]
    combos = {'FWD_ONLY': GRP}
    for a in arms:
        combos[a] = [a]
    for g in GRP:
        combos[f'{bn}+{g}'] = [base, g]
    combos[f'{bn}+CONC_FREE'] = [base, 'PATTERN', 'RATIO', 'ENERGY']
    combos[f'{bn}+NEWCOL'] = [base, 'PATTERN', 'ABS', 'RATIO', 'ENERGY']
    combos[f'{bn}+ALL'] = [base] + GRP
    for a in arms:
        if a != base:
            combos[f'{a[5:]}+PATTERN'] = [a, 'PATTERN']
            combos[f'{a[5:]}+NEWCOL'] = [a, 'PATTERN', 'ABS', 'RATIO', 'ENERGY']
            combos[f'{a[5:]}+ALL'] = [a] + GRP
    out = {}
    for regime in ('MASS', 'FORMULA'):
        d = df if regime == 'MASS' else df[df.same_formula]
        n_c = d.groupby('q').size()
        d = d[d.q.isin(n_c.index[n_c >= 2])]
        qs = np.sort(d.q.unique())
        code = pd.Series(np.arange(len(qs)), index=qs)
        qcode = code[d.q.values].values.copy()
        nq = len(qs)
        info = qi.loc[qs].copy()
        info['n_cand'] = d.groupby('q').size().loc[qs].values
        harm = np.cumsum(1.0 / np.arange(1, 26))
        info['rand_mrr'] = [harm[min(n, 25) - 1] / n for n in info.n_cand]
        info['rand_top1'] = 1.0 / info.n_cand
        cols = arms + GRP
        Ft = torch.as_tensor(d[cols].values.astype(np.float32), device=DEV)
        qc = torch.as_tensor(qcode, device=DEV)
        tr = torch.as_tensor(d.is_true.values.copy(), device=DEV)
        cnt = torch.zeros(nq, device=DEV).index_add_(0, qc, torch.ones(len(qc), device=DEV))
        mean = torch.zeros(nq, Ft.shape[1], device=DEV).index_add_(0, qc, Ft) / cnt[:, None]
        sd = ((Ft - mean[qc]) ** 2).mean(0).sqrt() + 1e-9
        Fs = Ft / sd
        halfA_q = torch.as_tensor((info.half.values == 'A'), device=DEV)
        mA = halfA_q[qc]
        qa = torch.nonzero(halfA_q).squeeze(1)
        remap = torch.full((nq,), -1, device=DEV, dtype=torch.long)
        remap[qa] = torch.arange(len(qa), device=DEV)
        qcA, trA = remap[qc[mA]], tr[mA]
        res, rr = {}, {}
        for name, feats in combos.items():
            j = [cols.index(f) for f in feats]
            w, loss = fit_weights(Fs[mA][:, j], qcA, trA, len(qa))
            score = (Fs[:, j] * torch.as_tensor(w, device=DEV)).sum(1)
            rk = ranks(score, qc, tr, nq)
            q = info.assign(rank=rk)
            q['rr'] = np.where(q['rank'] <= 25, 1.0 / q['rank'], 0.0)
            q['top1'] = (q['rank'] < 1.5).astype(float)
            q['hit25'] = (q['rank'] <= 25).astype(float)
            rr[name] = q
            res[name] = {'weights': dict(zip(feats, map(float, w))), 'loss_A': loss}
            for half in ('B', 'NP'):
                z = q[q.half == half]
                if len(z):
                    res[name][half] = {'n': int(len(z)), 'mrr': float(z.rr.mean()), 'top1': float(z.top1.mean()),
                                       'hit25': float(z.hit25.mean())}
            zb = q[q.half == 'B']
            for lo, hi in ((1, 1), (2, 3), (4, 99)):
                zz = zb[(zb.n_spec >= lo) & (zb.n_spec <= hi)]
                res[name][f'B_nspec{lo}-{hi}'] = {'n': int(len(zz)), 'mrr': float(zz.rr.mean())}
            if 'lbpi' in zb:
                for lo, hi in ((0, 4.5), (4.5, 5.5), (5.5, 6.5), (6.5, 99)):
                    zz = zb[(zb.lbpi >= lo) & (zb.lbpi < hi)]
                    res[name][f'B_lbpi{lo}-{hi}'] = {'n': int(len(zz)), 'mrr': float(zz.rr.mean())}
        rng = np.random.default_rng(0)
        b0 = rr[base]
        for name, q in rr.items():
            for half in ('B', 'NP'):
                m = (q.half == half).values
                if not m.any() or name == base:
                    continue
                dd = pd.DataFrame({'s': q.scaffold.values[m], 'd': (q.rr.values - b0.rr.values)[m],
                                   't': (q.top1.values - b0.top1.values)[m]})
                g = dd.groupby('s').agg(d=('d', 'sum'), t=('t', 'sum'), n=('d', 'size'))
                bs, bt = [], []
                for _ in range(500):
                    ix = rng.integers(0, len(g), len(g))
                    n = g.n.values[ix].sum()
                    bs.append(g.d.values[ix].sum() / n)
                    bt.append(g.t.values[ix].sum() / n)
                res[name][half].update({
                    'd_mrr_vs_A0': float(dd.d.mean()),
                    'd_mrr_ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    'd_top1_vs_A0': float(dd.t.mean()),
                    'd_top1_ci': [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                    'queries_up_down': [int((dd.d > 1e-9).sum()), int((dd.d < -1e-9).sum())]})
        zb = info[info.half == 'B']
        zn = info[info.half == 'NP']
        res['RANDOM'] = {'B': {'n': int(len(zb)), 'mrr': float(zb.rand_mrr.mean()), 'top1': float(zb.rand_top1.mean())}}
        if len(zn):
            res['RANDOM']['NP'] = {'n': int(len(zn)), 'mrr': float(zn.rand_mrr.mean()), 'top1': float(zn.rand_top1.mean())}
        res['_meta'] = {'n_queries': int(nq), 'mean_cand_B': float(zb.n_cand.mean())}
        out[regime] = res
        print(f'===== {regime}: queries {nq}, half B {len(zb)}, mean cands {zb.n_cand.mean():.1f}, NP {len(zn)}')
        print(f"{'combo':15s} {'MRR_B':>6s} {'top1':>6s} {'hit25':>5s} {'dMRR vs A0 [CI95]':>27s} {'up/down':>12s} | {'MRR_NP':>6s} {'top1':>6s} {'dMRR_NP [CI95]':>26s}")
        r_ = res['RANDOM']
        print(f"{'RANDOM':15s} {r_['B']['mrr']:6.4f} {r_['B']['top1']:6.4f}" + (f"{'':47s} | {r_['NP']['mrr']:6.4f} {r_['NP']['top1']:6.4f}" if 'NP' in r_ else ''))
        for name in combos:
            b = res[name]['B']
            s = f"{name:15s} {b['mrr']:6.4f} {b['top1']:6.4f} {b['hit25']:5.3f} "
            s += (f"{b['d_mrr_vs_A0']:+7.4f} [{b['d_mrr_ci'][0]:+.4f},{b['d_mrr_ci'][1]:+.4f}] {str(b['queries_up_down']):>12s}"
                  if 'd_mrr_vs_A0' in b else ' ' * 40)
            if 'NP' in res[name]:
                n = res[name]['NP']
                s += f" | {n['mrr']:6.4f} {n['top1']:6.4f} "
                if 'd_mrr_vs_A0' in n:
                    s += f"{n['d_mrr_vs_A0']:+7.4f} [{n['d_mrr_ci'][0]:+.4f},{n['d_mrr_ci'][1]:+.4f}]"
            print(s)
        print('-- MRR on half B by median log10 BPI of the query spectra (n) and by number of spectra')
        for name in arms + [f'{bn}+NEWCOL', f'{bn}+ALL']:
            if name in res:
                print(f'{name:12s}', ' '.join(f"{k[6:]}:{v['mrr']:.3f}({v['n']})" for k, v in res[name].items() if k.startswith('B_lbpi')),
                      '|', ' '.join(f"{k[7:]}:{v['mrr']:.3f}" for k, v in res[name].items() if k.startswith('B_nspec')))
        for name in (f'{bn}+PATTERN', f'{bn}+NEWCOL', f'{bn}+ALL'):
            print(name, 'weights', {k: round(v, 3) for k, v in res[name]['weights'].items()})
        sys.stdout.flush()
    (R / f's3_metrics_{tag}_{bn}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

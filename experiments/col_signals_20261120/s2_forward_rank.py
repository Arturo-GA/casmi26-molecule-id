"""S1+S2: forward model structure -> acquisition observables, then ranking among same-formula isomers.

Run with the local GPU interpreter (.cache/casmi-gpu). Outputs results/s2_metrics.json and
results/s2_scores.parquet (per query x candidate group log-likelihoods, for S3).
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parent / 'results'
SEED = int(os.environ.get('CASMI_SEED', '0'))
torch.manual_seed(SEED)
np.random.seed(SEED)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

GROUPS = {
    'PATTERN': ['has_MmH', 'has_FA', 'has_Na', 'has_NH4', 'has_K', 'has_Cl', 'has_MH'],
    'ABS': ['tic_MH_mean', 'tic_MmH_mean'],
    'RATIO': ['d_posneg', 'd_MH_Na', 'd_MH_FA_40', 'd_MmH_FA_40'],
    'ENERGY': ['lsurv_MH_20', 'lsurv_MH_st', 'lsurv_MH_40', 'dtic_MH_20_40', 'dtic_MH_40_60', 'dtic_MH_st_40',
               'lsurv_MmH_20', 'lsurv_MmH_st', 'lsurv_MmH_40', 'dtic_MmH_20_40', 'dtic_MmH_40_60'],
    'SHAPE': ['ent_MH_20', 'ent_MH_40', 'ent_MH_60', 'depth_MH_20', 'depth_MH_40', 'depth_MH_60', 'nfr_MH_40',
              'nfr_MH_60', 'ent_MmH_40', 'ent_MmH_60', 'depth_MmH_40', 'depth_MmH_60'],
    'ISO': ['m1r_MH', 'm2r_MH'],
}
BINARY = set(GROUPS['PATTERN'])


def hsplit(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    t0 = time.time()
    meta = pd.read_parquet(R / 'struct_meta.parquet')
    fp = np.load(R / 'struct_fp.npy')
    ds = np.load(R / 'struct_desc.npy')
    obs = pd.read_parquet(R / 'obs_e180.parquet')
    obs['tic_MH_mean'] = obs[[c for c in obs if c.startswith('tic_MH_')]].mean(axis=1)
    obs['tic_MmH_mean'] = obs[[c for c in obs if c.startswith('tic_MmH_')]].mean(axis=1)
    obs['d_posneg'] = obs[['d_posneg_40', 'd_posneg_st']].mean(axis=1)
    obs['d_MH_Na'] = obs[['d_MH_Na_st', 'd_MH_Na_40']].mean(axis=1)
    targets = [t for g in GROUPS.values() for t in g]
    ds = np.nan_to_num(ds, nan=0.0, posinf=0.0, neginf=0.0)
    ds = np.clip(ds, -1e4, 1e4)
    # scaffold split; molecules without scaffold (acyclic) are split by their own key
    key = np.where(meta.scaffold.values == '', meta.inchikey14.values, meta.scaffold.values)
    h = np.array([hsplit(k) for k in key])
    is_eval = h < 0.15
    is_val = (h >= 0.15) & (h < 0.22)
    in_e = meta.inchikey14.isin(obs.index).values
    idx_of = pd.Series(np.arange(len(meta)), index=meta.inchikey14.values)
    Y = np.full((len(meta), len(targets)), np.nan, dtype=np.float32)
    Y[idx_of[obs.index].values] = obs[targets].values.astype(np.float32)
    fit = in_e & ~is_eval & ~is_val
    val = in_e & is_val
    ev = in_e & is_eval
    print('fit', fit.sum(), 'val', val.sum(), 'eval', ev.sum(), flush=True)
    mu = ds[fit].mean(0)
    sd = ds[fit].std(0) + 1e-6
    X = np.concatenate([(ds - mu) / sd, fp.astype(np.float32)], axis=1).astype(np.float32)
    isbin = np.array([t in BINARY for t in targets])
    ym = np.nanmean(Y[fit], axis=0)
    ys = np.nanstd(Y[fit], axis=0) + 1e-6
    ym[isbin] = 0.0
    ys[isbin] = 1.0
    Yz = (Y - ym) / ys

    def train(Xm, tag):
        Xt = torch.tensor(Xm, device=DEV)
        Yt = torch.tensor(np.nan_to_num(Yz, nan=0.0), device=DEV)
        Mt = torch.tensor(~np.isnan(Yz), device=DEV)
        bt = torch.tensor(isbin, device=DEV)
        net = torch.nn.Sequential(torch.nn.Linear(Xm.shape[1], 1024), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                                  torch.nn.Linear(1024, 512), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                                  torch.nn.Linear(512, len(targets))).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        fi = torch.tensor(np.where(fit)[0], device=DEV)
        vi = torch.tensor(np.where(val)[0], device=DEV)
        best, best_state, bad = 1e9, None, 0

        def loss_fn(idx):
            out = net(Xt[idx])
            y, m = Yt[idx], Mt[idx]
            lb = torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction='none')
            lr_ = torch.nn.functional.huber_loss(out, y, reduction='none', delta=2.0)
            l = torch.where(bt, lb, lr_) * m
            return (l.sum(0) / m.sum(0).clamp(min=1)).mean()

        for ep in range(60):
            net.train()
            perm = fi[torch.randperm(len(fi), device=DEV)]
            for i in range(0, len(perm), 1024):
                opt.zero_grad()
                loss_fn(perm[i:i + 1024]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = loss_fn(vi).item()
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 6:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            P = torch.cat([net(Xt[i:i + 8192]) for i in range(0, len(Xt), 8192)]).cpu().numpy()
        print(tag, 'epochs', ep + 1, 'val loss', round(best, 4), f'{time.time() - t0:.0f}s', flush=True)
        return P

    P = train(X, 'full')
    Pm = train(X[:, [0]], 'mass_only')  # control: MolWt only

    # S1 metrics on eval scaffolds
    s1 = {}
    resid_sd = np.ones(len(targets), dtype=np.float32)
    for j, t in enumerate(targets):
        m = ev & ~np.isnan(Y[:, j])
        mv = val & ~np.isnan(Y[:, j])
        if m.sum() < 50:
            continue
        if isbin[j]:
            if 0 < Y[m, j].mean() < 1:
                s1[t] = {'n': int(m.sum()), 'rate': float(Y[m, j].mean()), 'auc': float(roc_auc_score(Y[m, j], P[m, j])),
                         'auc_mass_only': float(roc_auc_score(Y[m, j], Pm[m, j]))}
        else:
            r = Yz[m, j] - P[m, j]
            rm = Yz[m, j] - Pm[m, j]
            var = Yz[m, j].var()
            resid_sd[j] = (Yz[mv, j] - P[mv, j]).std() if mv.sum() > 20 else 1.0
            s1[t] = {'n': int(m.sum()), 'sd_raw': float(Y[m, j].std()), 'r2': float(1 - r.var() / var),
                     'r2_mass_only': float(1 - rm.var() / var)}
    for t, d in s1.items():
        print(t, d, flush=True)

    # S2: ranking among same-formula isomers (candidates: all train structures with same formula)
    form_groups = meta.groupby('molecular_formula').indices
    eval_idx = np.where(ev)[0]
    gnames = list(GROUPS)
    gcols = {g: [targets.index(t) for t in GROUPS[g]] for g in gnames}
    rows = []
    sig = 1 / (1 + np.exp(-np.clip(P, -30, 30)))
    for qi in eval_idx:
        cand = form_groups[meta.molecular_formula.iat[qi]]
        if len(cand) < 2:
            continue
        y = Y[qi]
        yz = Yz[qi]
        ll = np.zeros((len(cand), len(gnames)), dtype=np.float32)
        for gi, g in enumerate(gnames):
            for j in gcols[g]:
                if np.isnan(y[j]):
                    continue
                if isbin[j]:
                    p = np.clip(sig[cand, j], 1e-4, 1 - 1e-4)
                    ll[:, gi] += np.log(p) if y[j] > 0.5 else np.log(1 - p)
                else:
                    ll[:, gi] += -0.5 * ((yz[j] - P[cand, j]) / resid_sd[j]) ** 2
        for ci, c in enumerate(cand):
            rows.append((qi, c, int(c == qi), len(cand), *ll[ci]))
    sc = pd.DataFrame(rows, columns=['q', 'c', 'is_true', 'n_cand'] + gnames)
    sc['scaffold'] = key[sc.q.values]
    sc.to_parquet(R / 's2_scores.parquet')
    nq = sc.q.nunique()
    print('queries with >=2 isomers', nq, 'rows', len(sc), f'{time.time() - t0:.0f}s', flush=True)

    def rank_metrics(score, df):
        # mid-rank for ties
        d = df.assign(s=score)
        tr = d[d.is_true == 1].set_index('q').s
        ts = tr.reindex(d.q).values
        gt = (d.s.values > ts + 1e-9)
        eq = (np.abs(d.s.values - ts) <= 1e-9)
        g = pd.DataFrame({'q': d.q.values, 'n_gt': gt, 'n_eq': eq}).groupby('q').sum()
        rank = 1 + g['n_gt'] + (g['n_eq'] - 1) / 2.0
        return rank

    out = {'s1': s1, 'n_queries': int(nq)}
    qinfo = sc.drop_duplicates('q').set_index('q')[['n_cand', 'scaffold']]
    harm = lambda n: sum(1.0 / k for k in range(1, int(min(n, 25)) + 1)) / n  # noqa: E731
    qinfo['rand_mrr'] = qinfo.n_cand.map(harm)
    qinfo['rand_top1'] = 1.0 / qinfo.n_cand
    # split queries into A/B by scaffold hash for weight fitting
    qinfo['half'] = [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qinfo.scaffold]
    res = {}
    ranks = {}
    for g in gnames:
        ranks[g] = rank_metrics(sc[g].values, sc)
    # listwise weight fit on half A
    Aq = set(qinfo.index[qinfo.half == 'A'])
    dA = sc[sc.q.isin(Aq)]
    F = torch.tensor(dA[gnames].values, dtype=torch.float32)
    qcode = torch.tensor(pd.factorize(dA.q)[0])
    tru = torch.tensor(dA.is_true.values, dtype=torch.bool)
    w = torch.zeros(len(gnames), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    nA = int(qcode.max()) + 1
    for _ in range(300):
        opt.zero_grad()
        s = (F * torch.nn.functional.softplus(w)).sum(1)
        mx = torch.zeros(nA).scatter_reduce(0, qcode, s, reduce='amax', include_self=False)
        lse = torch.log(torch.zeros(nA).scatter_add(0, qcode, torch.exp(s - mx[qcode]))) + mx
        loss = (lse - s[tru]).mean() if False else (lse.sum() - s[tru].sum()) / nA
        loss.backward()
        opt.step()
    wv = torch.nn.functional.softplus(w).detach().numpy()
    out['weights'] = dict(zip(gnames, map(float, wv)))
    print('weights', out['weights'])
    combos = {'ALL': gnames, 'NO_SHAPE_ISO': ['PATTERN', 'ABS', 'RATIO', 'ENERGY'],
              'CONC_FREE': ['PATTERN', 'RATIO', 'ENERGY']}
    for cn, gl in combos.items():
        s = sum(sc[g].values * wv[gnames.index(g)] for g in gl)
        ranks[cn] = rank_metrics(s, sc)
    rng = np.random.default_rng(0)
    for name, rk in ranks.items():
        q = qinfo.join(rk.rename('rank'))
        q['rr'] = np.where(q['rank'] <= 25, 1.0 / q['rank'], 0.0)
        q['top1'] = (q['rank'] < 1.5).astype(float)
        for half in ('A', 'B', 'AB'):
            qq = q if half == 'AB' else q[q.half == half]
            # bootstrap by scaffold
            sg = qq.groupby('scaffold')[['rr', 'rand_mrr', 'top1', 'rand_top1']].sum()
            cnt = qq.groupby('scaffold').size()
            d_mrr, d_top = [], []
            for _ in range(300):
                ix = rng.integers(0, len(sg), len(sg))
                n = cnt.values[ix].sum()
                d_mrr.append((sg.rr.values[ix].sum() - sg.rand_mrr.values[ix].sum()) / n)
                d_top.append((sg.top1.values[ix].sum() - sg.rand_top1.values[ix].sum()) / n)
            res[f'{name}|{half}'] = {
                'n': int(len(qq)), 'mrr': float(qq.rr.mean()), 'rand_mrr': float(qq.rand_mrr.mean()),
                'top1': float(qq.top1.mean()), 'rand_top1': float(qq.rand_top1.mean()),
                'd_mrr_ci': [float(np.percentile(d_mrr, 2.5)), float(np.percentile(d_mrr, 97.5))],
                'd_top1_ci': [float(np.percentile(d_top, 2.5)), float(np.percentile(d_top, 97.5))]}
        # by candidate-set size (half B only)
        qb = q[q.half == 'B']
        for lo, hi in ((2, 3), (4, 10), (11, 50), (51, 10 ** 6)):
            z = qb[(qb.n_cand >= lo) & (qb.n_cand <= hi)]
            if len(z):
                res[f'{name}|B|n{lo}-{hi}'] = {'n': int(len(z)), 'mrr': float(z.rr.mean()),
                                               'rand_mrr': float(z.rand_mrr.mean()), 'top1': float(z.top1.mean()),
                                               'rand_top1': float(z.rand_top1.mean())}
    out['s2'] = res
    (R / 's2_metrics.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    for k, v in res.items():
        if k.endswith('|B') or k.endswith('|AB'):
            print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

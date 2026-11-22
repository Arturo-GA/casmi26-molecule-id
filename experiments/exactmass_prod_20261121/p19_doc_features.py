"""P19 (exploratory): is there a better documentation prior than pop = log1p(substances) + log1p(pubmed)?

Population of P18: natural products of the training file outside enveda-180 ("molecules somebody measured"), ranked
among the natural-product pool structures of the same formula. Each public documentation field alone, and a
within-formula softmax over all of them fitted on half of the formulas (hash split) and tested on the other half.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p19_doc_features.py
Output: results/p19_doc_features.json
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'pubchem_popularity_prior'
FEATS = ['log1p_substances', 'log1p_pubmed', 'log1p_patents', 'n_depositors', 'n_vendors', 'log1p_mesh', 'src_spectral_library',
         'src_metabolite_pathway', 'src_natural_product', 'src_chebi', 'src_drug', 'src_food', 'src_toxicology', 'src_chemical_vendor', 'src_wikidata',
         'np_coconut', 'np_lotus']


def main():
    pool = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'formula', 'pop'] + FEATS)
    pool = pool.groupby('inchikey14', as_index=False).agg({**{'formula': 'first', 'pop': 'max'}, **{f: 'max' for f in FEATS}})
    pool = pool[(pool.np_coconut > 0) | (pool.np_lotus > 0)].reset_index(drop=True)
    for f in ('n_depositors', 'n_vendors'):
        pool[f] = np.log1p(pool[f].clip(lower=0).astype(float))
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_enveda180', 'in_np_examples'])
    measured = set(sm.inchikey14[~sm.in_enveda180])
    panel = set(sm.inchikey14[sm.in_np_examples])
    pool['y'] = pool.inchikey14.isin(measured)
    pool['panel'] = pool.inchikey14.isin(panel)
    g = pool.groupby('formula')
    pool['n_iso'] = g['y'].transform('size')
    pool = pool[pool.n_iso >= 2].reset_index(drop=True)
    pool['half'] = [int(hashlib.md5(f.encode()).hexdigest(), 16) % 2 for f in pool.formula]
    print(f'natural-product pool structures in formulas with >= 2 of them: {len(pool)} | measured: {int(pool.y.sum())} | panel: {int(pool.panel.sum())}')

    def top1(score, mask=None, target='y'):
        """share of target molecules that are the single best of their formula by `score` (ties: average rank)."""
        d = pool.assign(s=score)
        d['r'] = d.groupby('formula')['s'].rank(ascending=False, method='average')
        t = d[d[target]] if mask is None else d[d[target] & mask]
        return float((t.r < 1.5).mean()), float((t.r <= 3).mean()), float(np.where(t.r <= 25, 1 / t.r, 0).mean()), int(len(t))

    res = {'single': {}}
    print('single fields (measured molecule best documented of its formula | within 3 | MRR)')
    for f in ['pop'] + FEATS[:6]:
        a, b, c, n = top1(pool[f].values)
        p1, p3, pm, pn = top1(pool[f].values, target='panel')
        res['single'][f] = dict(top1=a, top3=b, mrr=c, n=n, panel_top1=p1, panel_mrr=pm)
        print(f'  {f:22s} all measured (n={n}): {100 * a:5.1f} % | {100 * b:5.1f} % | {c:.3f}    panel (n={pn}): {100 * p1:5.1f} % | {pm:.3f}')
    # within-formula softmax over every field, fitted on half 0, tested on half 1 (and the reverse)
    X = pool[FEATS].values.astype(np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xz = torch.tensor((X - mu) / sd)
    fid = torch.tensor(pd.factorize(pool.formula)[0])
    y = torch.tensor(pool.y.values)
    n_f = int(fid.max()) + 1
    out = np.zeros(len(pool), np.float32)
    weights = {}
    for h in (0, 1):
        trm = torch.tensor(pool.half.values == h)
        w = torch.zeros(len(FEATS), requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=0.5, max_iter=200, history_size=20, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            s = Xz @ w
            # log-softmax within each formula; loss = -mean over measured molecules of their log-probability
            m = torch.full((n_f,), -1e9).scatter_reduce(0, fid, s, 'amax')
            lse = torch.log(torch.zeros(n_f).scatter_add(0, fid, torch.exp(s - m[fid]))) + m
            lp = s - lse[fid]
            loss = -(lp[trm & y]).mean() + 1e-3 * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        te = pool.half.values != h
        out[te] = (Xz @ w).detach().numpy()[te]
        weights[h] = {f: round(float(v), 3) for f, v in zip(FEATS, w.detach())}
    a, b, c, n = top1(out)
    p1, p3, pm, pn = top1(out, target='panel')
    a0, b0, c0, _ = top1(pool['pop'].values)
    res['fitted'] = dict(top1=a, top3=b, mrr=c, n=n, panel_top1=p1, panel_mrr=pm, weights=weights)
    print(f'fitted softmax over {len(FEATS)} fields (cross-fitted by formula): {100 * a:5.1f} % | {100 * b:5.1f} % | {c:.3f}    panel: {100 * p1:5.1f} % | {pm:.3f}')
    print(f'pop for comparison:                                              {100 * a0:5.1f} % | {100 * b0:5.1f} % | {c0:.3f}')
    print('weights (standardised fields, half 0):', weights[0])
    one = pd.read_parquet(SRC / 'packall_meta.parquet', columns=['inchikey14', 'ingest_lib']).groupby('inchikey14').ingest_lib.nunique()
    few = pool.inchikey14.map(one).fillna(0).values == 1
    for label, score in (('pop', pool['pop'].values), ('fitted', out)):
        a, b, c, n = top1(score, mask=few)
        res[f'one_library_{label}'] = dict(top1=a, top3=b, mrr=c, n=n)
        print(f'  measured in one library only (n={n}), {label:6s}: {100 * a:5.1f} % | {100 * b:5.1f} % | {c:.3f}')
    (OUT / 'p19_doc_features.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

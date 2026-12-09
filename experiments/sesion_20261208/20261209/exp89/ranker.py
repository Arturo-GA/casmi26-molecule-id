"""EXP89 step 2: small LambdaMART over existing layer scores, family-grouped CV on 357 queries.

Arms: ranker (reorders the .531 top-25), hybrid (Exp64 head kept where Exp64 changed the head, rest by
ranker order). Compared with baseline and Exp64 under uniform and Enveda weights, plus without Rypar.
Control: the same ranker trained with labels permuted within query (should give ~0).
"""
import json, sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp85'))
import transport_finales as T  # noqa: E402

FEATS = ['baseline_rank', 'main_rank', 'prefusion_rank', 'engine2_rank', 'pubchem_rank', 'ice', 'gl', 'library_max',
         'frnet', 'frnet_rel', 'frnet_rk', 'frnet_nan', 'ice_rel', 'ice_rk', 'gl_rel', 'gl_rk']
PARAMS = dict(objective='lambdarank', n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=60,
              reg_lambda=20.0, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, verbose=-1,
              lambdarank_truncation_level=25, random_state=8901)


def meta():
    """357-query frame with ranks of baseline/Exp64, family, panel and Enveda weights (as exp87/eval_p63)."""
    pub2, d294, _ = T.build()
    r63 = pd.read_csv(ROOT / 'exp87/p63_ranks.csv', index_col=0)
    cols = ['baseline_rank', 'actual_frnet_ice_tail_rank', 'panel', 'family', 'mass', 'peaks', 'modes', 'instrument',
            'pathway', 'heavy', 'glyco', 'superclass']
    r63['modes'] = r63.get('modes', None)
    import pyarrow.parquet as pq
    sp = pq.read_table(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet').to_pandas()
    labels = {}
    for f in ('exp29/labels.json', 'exp83/panel/labels.json'):
        labels.update({r['molecule_id']: r for r in json.loads((ROOT / f).read_bytes())})
    ext = T.describe(sp[['molecule_id'] + T.FIELDS], lambda m: labels[m]['truth_metric_key'], lambda m: labels[m]['smiles']).set_index('mid')
    df63 = r63[['baseline_rank', 'actual_frnet_ice_tail_rank', 'panel', 'family']].join(ext)
    all_ = pd.concat([d294[cols], df63[cols]])
    w = T.kernel_weights(pub2, all_.reset_index().rename(columns={'index': 'mid'}))
    return all_, w


def rank_from(order_keys, truth_idx):
    return order_keys.index(truth_idx) + 1 if truth_idx in order_keys else 0


def main():
    D = pd.read_parquet(HERE / 'features.parquet')
    if '--sisters' in sys.argv:
        sf = pd.read_parquet(ROOT / 'exp86/sister_feat.parquet').groupby(['molecule_id', 'metric_key']).max().reset_index()
        D = D.merge(sf, on=['molecule_id', 'metric_key'], how='left')
        D[['sis_site', 'sis_support']] = D[['sis_site', 'sis_support']].fillna(0.0)
        FEATS.extend(['sis_site', 'sis_support'])
    M, wE = meta()
    D = D[D.molecule_id.isin(M.index)].copy()
    D['family'] = D.molecule_id.map(M.family)
    D = D.sort_values(['molecule_id', 'baseline_rank']).reset_index(drop=True)
    X = D[FEATS].astype(float).to_numpy()
    y = D.label.astype(int).to_numpy()
    qids = D.molecule_id.to_numpy()
    out = {}
    for arm, yy in (('real', y), ('permuted', None)):
        if yy is None:
            rng = np.random.default_rng(8902)
            yy = D.groupby('molecule_id').label.transform(lambda s: rng.permutation(s.to_numpy())).astype(int).to_numpy()
        pred = np.zeros(len(D))
        for tr, te in GroupKFold(n_splits=5).split(X, yy, groups=D.family):
            trd = D.iloc[tr]
            grp = trd.groupby('molecule_id', sort=False).size().reindex(pd.unique(trd.molecule_id)).to_numpy()
            m = lgb.LGBMRanker(**PARAMS)
            m.fit(X[tr], yy[tr], group=grp)
            pred[te] = m.predict(X[te])
        D['score_' + arm] = pred
    rows = {}
    blind = json.loads((ROOT / 'exp64/blind.json').read_bytes())
    e64_head = {mid: item['actual']['frnet_ice_tail'][0] for p in blind.values() for mid, item in p.items()}
    sub63 = pd.read_csv(ROOT / 'exp87/p63_out/submission_exp64.csv', dtype=str).set_index('molecule_id').smiles
    sys.path.insert(0, str(ROOT / 'exp09/runtime'))
    from metric_key import metric_key
    for mid in sub63.index:
        e64_head[mid] = metric_key(sub63[mid].split(';')[0])
    for mid, g in D.groupby('molecule_id'):
        keys = g.metric_key.tolist()
        truth = g.metric_key[g.label].iloc[0] if g.label.any() else None
        rec = {}
        for arm in ('real', 'permuted'):
            order = [k for _, k in sorted(zip(-g['score_' + arm].to_numpy(), keys), key=lambda t: t[0])]
            rec['ranker_' + arm] = rank_from(order, truth)
            h = e64_head.get(mid)
            if h and h != keys[0]:
                hyb = [h] + [k for k in order if k != h]
            else:
                hyb = order
            rec['hybrid_' + arm] = rank_from(hyb[:25], truth)
        rows[mid] = rec
    R = pd.DataFrame.from_dict(rows, orient='index')
    A = M.join(R)
    for c in R.columns:
        A[c] = A[c].fillna(0).astype(int)
    res = {}
    for subset, mask in (('357', A.index == A.index), ('sin_rypar', A.panel != 'rypar')):
        S = A[mask]
        for wn, w in (('uniforme', pd.Series(1.0, index=A.index)), ('Enveda', wE)):
            for col in ('actual_frnet_ice_tail_rank', 'ranker_real', 'hybrid_real', 'ranker_permuted', 'hybrid_permuted'):
                for ref in ('baseline_rank', 'actual_frnet_ice_tail_rank'):
                    if col == ref:
                        continue
                    res[f'{subset}|{wn}|{col}|vs_{ref}'] = T.summarize(S, w, col, ref=ref)
    tag = '_sisters' if '--sisters' in sys.argv else ''
    A.drop(columns=['modes', 'pathway']).to_csv(HERE / f'ranker_ranks{tag}.csv')
    (HERE / f'ranker{tag}.json').write_text(json.dumps(res, indent=1, default=list), encoding='utf-8')
    for k, s in res.items():
        print(f"{k:70s} {s['delta']:+.5f} {s['ci95']} 1st +{s['first_gain']}/-{s['first_loss']} resc {s['rescues']} loss {s['losses']}")
    imp = lgb.LGBMRanker(**PARAMS).fit(X, y, group=D.groupby('molecule_id', sort=False).size().reindex(pd.unique(D.molecule_id)).to_numpy())
    print(dict(sorted(zip(FEATS, imp.booster_.feature_importance('gain').round(1)), key=lambda t: -t[1])))


if __name__ == '__main__':
    main()


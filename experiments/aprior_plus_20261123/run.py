"""APRIOR+: the public adduct-pattern layer trained with other libraries (see PROTOCOL.txt).

    .venv\\Scripts\\python.exe -X utf8 experiments\\aprior_plus_20261123\\run.py
The functions of the public cell are executed as they are (features, LightGBM settings, likelihood, re-ranking);
only the training rows change. Output: results/aprior_plus.json and the table on stdout.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ICE = ROOT / 'experiments' / 'ice_tims_20261123'
R10 = ROOT / 'experiments' / 'r10_r8_confirmation_0479_gpu'
CELL = ROOT / 'research' / 'external' / 'aprior_cell' / 'cell19_aprior.py'
OUT = HERE / 'results'
RNG = np.random.default_rng(20261123)

src = CELL.read_text(encoding='utf-8')
NS = {}
exec(compile(src[:src.index('\nif "ROOT" in globals():')], 'aprior_cell', 'exec'), NS)   # definitions only, the cell's main is not run
OBS, TA = NS['_AP_OBS'], NS['_AP_TA']


def ci(x):
    x = np.asarray(x, float)
    b = RNG.choice(x, size=(2000, len(x)), replace=True).mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def train(libs, exclude, n_e180=60000, seed=0, trees=300):
    """Same recipe as ap_train of the public cell, with the training libraries as a parameter."""
    t0 = time.monotonic()
    tbl = pq.read_table(ROOT / 'data' / 'train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct'])
    tbl = tbl.filter(pc.is_in(tbl['ingest_lib'], value_set=pa.array(list(libs))))
    tbl = tbl.filter(pc.is_in(tbl['adduct'], value_set=pa.array(list(TA))))
    df = tbl.to_pandas()
    df = df[~df.inchikey14.isin(exclude)]
    keys = []
    rng = np.random.default_rng(seed)
    for lib in libs:
        k = np.array(sorted(df.loc[df.ingest_lib == lib, 'inchikey14'].unique()))
        if lib == 'enveda-180':
            k = k[rng.permutation(len(k))[:n_e180]]
        keys.append(k)
    keys = np.unique(np.concatenate(keys))
    d = df[df.inchikey14.isin(set(keys))]
    pairs = d[['inchikey14', 'adduct']].drop_duplicates()
    has = {a: set(pairs.loc[pairs.adduct == a, 'inchikey14']) for a in OBS}
    smi = dict(zip(d.inchikey14, d.normalized_smiles))
    feats = NS['_ap_featurizer']()
    X, Y = [], []
    for k in keys:
        f = feats(smi[k])
        if f is None:
            continue
        X.append(f)
        Y.append([k in has[a] for a in OBS])
    X, Y = np.stack(X), np.asarray(Y, np.float32)
    import lightgbm as lgb
    models = [lgb.LGBMClassifier(n_estimators=trees, learning_rate=0.05, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.5, random_state=seed, n_jobs=8, verbose=-1).fit(X, Y[:, j]) for j in range(len(OBS))]
    info = dict(libs=list(libs), train_molecules=int(len(X)), label_rates=[round(float(v), 3) for v in Y.mean(0)], seconds=round(time.monotonic() - t0, 1))
    print('trained', info, flush=True)
    return models, info


def benches():
    out = {}
    # natural-product examples (timsTOF): lists by the public A+B checkpoints
    bl = pd.read_parquet(ICE / 'private' / 'B_lists.parquet').sort_values(['molecule_id', 'pos'])
    bt = pd.read_parquet(ICE / 'payload' / 'B_test.parquet', columns=['molecule_id', 'adduct'])
    seen = bt.groupby('molecule_id').adduct.agg(set).to_dict()
    np_rows = []
    for m, g in bl.groupby('molecule_id', sort=True):
        t = np.flatnonzero(g.is_true.values)
        np_rows.append(dict(mid=m, smiles=g.smiles.tolist(), keys=g.scorer_key.tolist(), ti=int(t[0]) if len(t) else -1, seen=seen.get(m, set())))
    out['NP'] = np_rows
    keys = json.load(open(R10 / 'post_run_candidate_keys.json'))
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    sub = pd.read_csv(ICE / 'payload' / 'A_sub.csv', dtype=str, keep_default_na=False)
    at = pd.read_parquet(ICE / 'payload' / 'A_test.parquet', columns=['molecule_id', 'adduct'])
    seen = at.groupby('molecule_id').adduct.agg(set).to_dict()
    r_rows = []
    for m, s in zip(sub.molecule_id, sub.smiles):
        c = s.split(';')
        ks = [keys.get(x) for x in c]
        pos = [i for i, k in enumerate(ks) if k == labels[m]['key']]
        r_rows.append(dict(mid=m, smiles=c, keys=ks, ti=pos[0] if pos else -1, seen=seen.get(m, set()), conf=labels[m]['split'] == 'confirmation'))
    out['R10'] = r_rows
    return out


def logliks(models, feats, rows):
    res = []
    for r in rows:
        if not (r['seen'] & set(TA)):
            res.append(None)
            continue
        obs = {a: (a in r['seen']) for a in OBS}
        res.append(NS['ap_loglik'](models, feats, r['smiles'], obs))
    return res


def rr_after(r, ll):
    if r['ti'] < 0:
        return 0.0
    if ll is None:
        return 1.0 / (r['ti'] + 1)
    order = NS['ap_rerank'](list(range(len(r['smiles']))), ll)
    return 1.0 / (order.index(r['ti']) + 1)


def main():
    OUT.mkdir(exist_ok=True)
    B = benches()
    exclude = {k for rows in B.values() for r in rows for k in r['keys'] if k}
    print('bench molecules', {k: len(v) for k, v in B.items()}, '| keys excluded from training', len(exclude), flush=True)
    feats = NS['_ap_featurizer']()
    arms = {}
    info = {}
    for name, libs in (('E180', ('enveda-180',)), ('PLK', ('pluskal_ms2',)), ('POOL', ('enveda-180', 'pluskal_ms2'))):
        models, info[name] = train(libs, exclude)
        arms[name] = {b: logliks(models, feats, rows) for b, rows in B.items()}
    arms['AVG'] = {b: [None if (x is None or y is None) else [None if (u is None or v is None) else (u + v) / 2 for u, v in zip(x, y)]
                       for x, y in zip(arms['E180'][b], arms['PLK'][b])] for b in B}
    res = dict(train=info)
    for b, rows in B.items():
        base = np.array([0.0 if r['ti'] < 0 else 1.0 / (r['ti'] + 1) for r in rows])
        applied = int(sum(x is not None for x in arms['E180'][b]))
        print(f'\n== {b}: molecules {len(rows)}, answer in list {int((base > 0).sum())}, base MRR {base.mean():.4f}, layer applies to {applied}')
        got = {}
        for name in ('E180', 'PLK', 'POOL', 'AVG'):
            v = np.array([rr_after(r, ll) for r, ll in zip(rows, arms[name][b])])
            got[name] = v
            d = v - base
            line = dict(delta=float(d.mean()), ci=ci(d), up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()))
            if name != 'E180':
                e = v - got['E180']
                line.update(vs_e180=float(e.mean()), ci_vs_e180=ci(e), up_vs_e180=int((e > 1e-9).sum()), down_vs_e180=int((e < -1e-9).sum()))
            res[f'{b}|{name}'] = line
            extra = '' if name == 'E180' else (f" | frente a E180 {line['vs_e180']:+.4f} [{line['ci_vs_e180'][0]:+.4f},{line['ci_vs_e180'][1]:+.4f}] "
                                               f"suben/bajan {line['up_vs_e180']}/{line['down_vs_e180']}")
            print(f"  {name:5s} | {line['delta']:+.4f} [{line['ci'][0]:+.4f},{line['ci'][1]:+.4f}] suben/bajan {line['up']}/{line['down']}{extra}")
    (OUT / 'aprior_plus.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Evaluate the four layers on the new 63-query panel (40 MFSA + 23 Myco timsTOF) and on 357 combined.

Ranks of the truth (metric key) in each local submission CSV produced by EXP87; Enveda kernel
weights and family bootstrap exactly as exp85/transport_finales.py.
"""
import json, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp85'))
import transport_finales as T  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
OUT = HERE / 'p63_out'
LAYER = {'baseline_rank': 'submission_base0531.csv', 'actual_frnet_rank': 'submission_frnet.csv',
         'actual_frnet_ice_tail_rank': 'submission_exp64.csv', 'actual_frnet_tail_rank': 'submission_arm1.csv',
         'tail_only_rank': 'submission_tail_only.csv'}
SRC = {'mfsa': ROOT / 'exp29', 'mycoext': ROOT / 'exp83/panel'}


def main():
    labels, part = {}, {}
    for name, folder in SRC.items():
        for r in json.loads((folder / 'labels.json').read_bytes()):
            labels[r['molecule_id']] = r; part[r['molecule_id']] = name
    ranks = {}
    for col, f in LAYER.items():
        d = pd.read_csv(OUT / f, dtype=str, keep_default_na=False)
        for mid, s in zip(d.molecule_id, d.smiles):
            keys = [canonical(x) for x in s.split(';')[:25]]
            t = labels[mid]['truth_metric_key']
            ranks.setdefault(mid, {})[col] = keys.index(t) + 1 if t in keys else 0
    R = pd.DataFrame.from_dict(ranks, orient='index')
    assert len(R) == 63, len(R)
    sp = pq.read_table(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet').to_pandas()
    ext = T.describe(sp[['molecule_id'] + T.FIELDS], lambda m: labels[m]['truth_metric_key'], lambda m: labels[m]['smiles'])
    df = R.join(ext.set_index('mid'))
    df['panel'] = [part[m] for m in df.index]
    df['family'] = [T.family(labels[m]['smiles']) for m in df.index]
    pub_raw = pq.read_table(T.TRAIN, columns=['inchikey14', 'normalized_smiles'] + T.FIELDS,
                            filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().rename(columns={'inchikey14': 'molecule_id'})
    smi = pub_raw.groupby('molecule_id').normalized_smiles.first()
    pub = T.describe(pub_raw, lambda m: m, smi.get)
    arms = {k: v for k, v in T.ARMS.items()}
    res = {'p63': {}, 'p357': {}}
    w63 = {'uniforme': pd.Series(1.0, index=df.index), 'Enveda': T.kernel_weights(pub, df.reset_index().rename(columns={'index': 'mid'}))}
    for wn, w in w63.items():
        res['p63'][wn] = {a: T.summarize(df, w, c) for a, c in arms.items()}
    res['p63']['by_part'] = {p: {a: T.summarize(g, pd.Series(1.0, index=g.index), c) for a, c in arms.items()}
                             for p, g in df.groupby('panel')}
    res['p63']['strata_uniforme'] = {s: {a: T.summarize(df[np.asarray(m, bool)], w63['uniforme'], c) for a, c in arms.items()}
                                     for s, m in T.strata_of(df).items() if np.asarray(m, bool).any()}
    # combined 357
    pub2, d294, w294 = T.build()
    cols = list(LAYER) + ['panel', 'family', 'mass', 'peaks', 'modes', 'instrument', 'pathway', 'heavy', 'glyco', 'superclass']
    all_ = pd.concat([d294[cols], df[cols]])
    wall = {'uniforme': pd.Series(1.0, index=all_.index),
            'Enveda': T.kernel_weights(pub, all_.reset_index().rename(columns={'index': 'mid'}))}
    for wn, w in wall.items():
        res['p357'][wn] = {a: T.summarize(all_, w, c) for a, c in arms.items()}
        res['p357'][wn]['_source_share'] = (w.groupby(all_.panel).sum() / w.sum()).round(3).to_dict()
    res['p357']['strata_Enveda'] = {s: {a: T.summarize(all_[np.asarray(m, bool)], wall['Enveda'], c) for a, c in arms.items()}
                                    for s, m in T.strata_of(all_).items() if np.asarray(m, bool).any()}
    df.drop(columns=['modes', 'pathway']).to_csv(HERE / 'p63_ranks.csv')
    (HERE / 'eval_p63.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=list), encoding='utf-8')
    for blk in ('p63', 'p357'):
        for wn in ('uniforme', 'Enveda'):
            print(blk, wn, res[blk][wn].get('_source_share', ''))
            for a, s in res[blk][wn].items():
                if a.startswith('_') or s is None:
                    continue
                print(f"   {a:24s} {s['delta']:+.5f} {s['ci95']} ess {s['ess']} 1st +{s['first_gain']}/-{s['first_loss']} resc {s['rescues']} loss {s['losses']}")
    for p, v in res['p63']['by_part'].items():
        print('part', p, {a: (s['delta'], s['first_gain'], s['first_loss']) for a, s in v.items() if s})


if __name__ == '__main__':
    main()

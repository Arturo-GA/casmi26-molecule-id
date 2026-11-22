"""P3: the HR model in the neural-scorer slot of the REAL public pipeline, on the R10 exports.

R10 = 512 external molecules (MassSpecGym, Orbitrap, no collision energy, identities not in train) with the final
25 candidates of the public base in its frozen 0.465 order, the public neural scores and the truth keys
(experiments/r10_r8_confirmation_0479_gpu). The public rule is applied unchanged (leader-safe consensus,
w_top 0.25, w_mid 0.75, offset 3); only the neural score that feeds it changes.

    .cache\\casmi-gpu\\Scripts\\python.exe -I -B experiments\\exactmass_prod_20261121\\p3_r10.py MODEL [MODEL ...]
Models are averaged at the logit level. Output: results/r10_<tag>.json, results/r10_scores_<tag>.parquet
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
R10 = HERE.parent / 'r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(HERE))
import hr_model as HM  # noqa: E402
import rankfuse as RF  # noqa: E402

MIXES = {'public (kit only)': (1.0, 0.0), 'kit 2/3 + HR 1/3': (2 / 3, 1 / 3), 'kit 1/2 + HR 1/2': (0.5, 0.5),
         'kit 1/3 + HR 2/3': (1 / 3, 2 / 3), 'HR only': (0.0, 1.0)}
RULES = {'base rule .25/.75': (0.25, 0.75), 'leader .50/.75': (0.50, 0.75), 'leader .75/.75': (0.75, 0.75),
         'leader 1.0/.75': (1.0, 0.75), 'leader 2.0/.75': (2.0, 0.75), 'bold 1.0/1.0': (1.0, 1.0)}


def main():
    t0 = time.time()
    names = sys.argv[1:]
    tag = '+'.join(names)
    dev = os.environ.get('HR_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet')
    q = pd.read_parquet(R10 / 'cache' / 'pre_full_msg_queries.parquet')
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    train_keys = set(pd.read_parquet(HERE.parent / 'col_signals_20261120' / 'results' / 'struct_meta.parquet',
                                     columns=['inchikey14']).inchikey14)
    in_train = sum(d['key'] in train_keys for d in labels.values())
    models = [HM.load_model(OUT / f'{n}.pt', dev) for n in names]
    cfg = models[0][1]
    nets = [m[0] for m in models]
    bits, selected = HM.ensemble_layout([m[1] for m in models])
    cache = OUT / f'r10_fps_{bits}.npz'
    uniq = list(dict.fromkeys(ev.smiles))
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        fps = dict(zip(z['smiles'], z['fp']))
    else:
        got = HM.fingerprints(uniq, bits, processes=5, selected=selected)
        ok = [s for s in uniq if got[s] is not None]
        np.savez_compressed(cache, smiles=np.array(ok, dtype=object), fp=np.packbits(np.stack([got[s] for s in ok]), axis=1))
        fps = {s: np.packbits(got[s]) for s in ok}
    print('candidate fingerprints', len(fps), 'of', len(uniq), f'[{time.time() - t0:.0f}s]', flush=True)
    rows_of = {m: g.to_dict('records') for m, g in q.groupby('molecule_id', sort=False)}
    parts = []
    for mid, g in ev.groupby('molecule_id', sort=False):
        g = g.sort_values('baseline_rank', kind='stable').copy()
        have = np.array([s in fps for s in g.smiles])
        f = np.stack([np.unpackbits(fps[s])[:bits] if s in fps else np.zeros(bits, np.uint8) for s in g.smiles])
        sc = HM.molecule_scores(models, rows_of[mid], f, have, dev)
        g['hr_score'] = np.where(have, sc, np.nanmin(sc) if have.any() else 0.0)
        g['hr_ok'] = have
        parts.append(g)
    ev = pd.concat(parts, ignore_index=True)
    ev[['molecule_id', 'smiles', 'metric_key', 'baseline_rank', 'neural_score', 'hr_score', 'hr_ok']].to_parquet(
        OUT / f'r10_scores_{tag}.parquet', index=False)
    res = {'models': names, 'molecules': int(ev.molecule_id.nunique()), 'truth_keys_in_train': int(in_train),
           'unparsed_candidates': int((~ev.hr_ok).sum())}
    per = []
    for mid, g in ev.groupby('molecule_id', sort=False):
        lab = labels[mid]
        hit = np.flatnonzero(g.metric_key.values == lab['key'])
        ti = int(hit[0]) if len(hit) else None
        zk, zh = RF.zscore(g.neural_score.values), RF.zscore(g.hr_score.values)
        rec = dict(molecule_id=mid, split=lab['split'], present=ti is not None, baseline=RF.rr_at25(np.arange(len(g)), ti),
                   kit_alone=RF.rr_at25(np.argsort(-zk, kind='stable'), ti), hr_alone=RF.rr_at25(np.argsort(-zh, kind='stable'), ti))
        for rn, (wt, wm) in RULES.items():
            for mn, (a, b) in MIXES.items():
                rec[f'{rn} | {mn}'] = RF.rr_at25(RF.leader_safe_order(a * zk + b * zh, wt, wm), ti)
        per.append(rec)
    per = pd.DataFrame(per)
    per.to_csv(OUT / f'r10_per_molecule_{tag}.csv', index=False)
    ref = 'base rule .25/.75 | public (kit only)'
    for name, sub in (('all 512', per), ('confirmation 384', per[per.split == 'confirmation']),
                      ('answer in list', per[per.present])):
        block = {'n': int(len(sub)), 'answer_in_list': int(sub.present.sum())}
        for c in per.columns[3:]:
            d, ci = RF.paired_ci(sub[c].values - sub[ref].values)
            block[c] = dict(mrr=float(sub[c].mean()), top1=int((sub[c] == 1).sum()), delta_vs_public=d, ci95=ci,
                            up=int((sub[c] > sub[ref] + 1e-12).sum()), down=int((sub[c] < sub[ref] - 1e-12).sum()))
        res[name] = block
        print(f'--- {name}: n={len(sub)} answer in list {int(sub.present.sum())}')
        for c in per.columns[3:]:
            b = block[c]
            print(f"  {c:46s} MRR {b['mrr']:.4f} top1 {b['top1']:3d}  d {b['delta_vs_public']:+.4f} "
                  f"[{b['ci95'][0]:+.4f},{b['ci95'][1]:+.4f}]  +{b['up']}/-{b['down']}")
    (OUT / f'r10_{tag}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('truth keys in train:', in_train, f'[{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()

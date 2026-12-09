"""EXP86d: score sister-derived children with FRNet and decide where to insert them.

For each query with sisters: pool = children of the sisters' top-K .531 candidates (K=5) with the
linking modification, minus keys already in the query list. Each child gets
  frnet = max over the query's spectrum views of the FRNet logit, support = #sisters producing it.
The query's own top-9 .531 candidates are scored the same way. Policies (label-free):
  tail:  best child by (support, frnet) goes to position 23 if its frnet beats the median frnet of
         the query's top-9 (else no insertion).
  head2: best child goes to position 2 if support>=2 and frnet > max frnet of the top-9.
Control: sisters replaced by random queries of the same panel (same modifications).
Labels only for evaluation: rescues, losses, first places, delta MRR.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from siblings import PANELS, children, canonical  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp53'))
import replicate as R  # noqa: E402

K = 5
torch.set_num_threads(8)
scope, ff, nets, cfg = R.notebook_functions()


def frnet_scores(smiles, views):
    out = []
    for j in range(0, len(smiles), 8):
        vals, _, _ = scope['_f3_score_list'](ff, nets, views, smiles[j:j + 8])
        out.extend(float(z) if np.isfinite(z) else -np.inf for z in vals[0])
    return out


def rr(r):
    return 1 / r if 1 <= r <= 25 else 0.0


def main():
    L = pd.read_csv(HERE / 'links.csv')
    rows = []
    for name, (folder, results) in PANELS.items():
        labels = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((folder / 'labels.json').read_bytes())}
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        lists = {m: s.split(';') for m, s in base.items()}
        points = scope['_f3_spectra'](pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet'))
        mids = list(lists)
        rng = random.Random(8604)
        for q in mids:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty:
                continue
            views = points.get(q, [])
            if not views:
                continue
            qkeys = [canonical(s) for s in lists[q]]
            truth = labels[q]
            r0 = qkeys.index(truth) + 1 if truth in qkeys[:25] else 0
            own = frnet_scores(lists[q][:9], views)
            fin = [x for x in own if np.isfinite(x)]
            med, top = (float(np.median(fin)), max(fin)) if fin else (np.inf, np.inf)
            for arm in ('real', 'control'):
                pool, support = {}, defaultdict(set)
                for r in sub.itertuples():
                    s = r.s if arm == 'real' else rng.choice([m for m in mids if m not in (q, r.s)])
                    for p in lists[s][:K]:
                        for k, smi in children(p, r.mod, r.dir).items():
                            if k not in qkeys:
                                pool.setdefault(k, smi); support[k].add(s)
                if not pool:
                    rows.append(dict(panel=name, mid=q, arm=arm, base_rank=r0, pool=0)); continue
                keys = list(pool)
                sc = frnet_scores([pool[k] for k in keys], views)
                order = sorted(range(len(keys)), key=lambda i: (len(support[keys[i]]), sc[i]), reverse=True)
                bi = order[0]; best = keys[bi]
                truth_in_pool = truth in pool
                tpos = None
                if truth_in_pool:
                    tpos = 1 + sum(1 for i in range(len(keys)) if (len(support[keys[i]]), sc[i]) > (len(support[truth]), sc[keys.index(truth)]))
                rec = dict(panel=name, mid=q, arm=arm, base_rank=r0, pool=len(keys), truth_in_pool=truth_in_pool,
                           truth_pos_in_pool=tpos, best_support=len(support[best]), best_frnet=sc[bi], own_med=med, own_top=top,
                           best_is_truth=best == truth)
                for pol in ('tail', 'head2'):
                    if pol == 'tail':
                        fire, pos = sc[bi] > med, 23
                    else:
                        fire, pos = len(support[best]) >= 2 and sc[bi] > top, 2
                    newr = r0
                    if fire:
                        new = qkeys[:pos - 1] + [best] + [k for k in qkeys[pos - 1:]]
                        new = new[:25]
                        newr = new.index(truth) + 1 if truth in new else 0
                    rec[pol + '_fire'] = bool(fire)
                    rec[pol + '_rank'] = newr
                rows.append(rec)
        print(name, 'done', flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / 'frnet_pool.csv', index=False)
    out = {}
    for arm, g in D.groupby('arm'):
        o = dict(queries=int(len(g)), misses=int((g.base_rank == 0).sum()),
                 truth_in_pool=int(g.truth_in_pool.fillna(False).sum()),
                 truth_pool_top3=int((g.truth_pos_in_pool.fillna(99) <= 3).sum()),
                 best_is_truth=int(g.best_is_truth.fillna(False).sum()))
        for pol in ('tail', 'head2'):
            f = g[pol + '_fire'].fillna(False)
            nr = g[pol + '_rank'].fillna(g.base_rank)
            o[pol] = dict(fired=int(f.sum()),
                          rescues=int(((g.base_rank == 0) & (nr > 0)).sum()),
                          losses=int(((g.base_rank > 0) & (nr == 0)).sum()),
                          first_gain=int(((nr == 1) & (g.base_rank != 1)).sum()),
                          first_loss=int(((nr != 1) & (g.base_rank == 1)).sum()),
                          delta_mrr_over_294=round(float((nr.map(rr) - g.base_rank.map(rr)).sum() / 294), 5))
        out[arm] = o
    (HERE / 'frnet_pool.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

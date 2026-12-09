"""EXP86g: ICEBERG scores for sister-derived children (local GPU).

build: in.json for ice_runner.py with, per query with sisters, cands = own top-9 .531 + children of
       the real sisters' top-5 + children of control sisters' top-5 (same seed as frnet_pool.py).
eval : rank the pool by ICE (and by support then ICE); head policy = best child to position 2 if its
       ICE beats every own top-9 ICE by a margin; tail policy = position 23 if it beats the own median.
Labels only for evaluation.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from siblings import PANELS, children, canonical  # noqa: E402

K = 5
OUT = HERE / 'ice'


def rr(r):
    return 1 / r if 1 <= r <= 25 else 0.0


def pools():
    L = pd.read_csv(HERE / 'links.csv')
    for name, (folder, results) in PANELS.items():
        labels = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((folder / 'labels.json').read_bytes())}
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        lists = {m: s.split(';') for m, s in base.items()}
        mids = list(lists)
        rng = random.Random(8604)
        sp = pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet')
        for q in mids:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty:
                continue
            qkeys = [canonical(s) for s in lists[q]]
            arms = {}
            for arm in ('real', 'control'):
                pool, support = {}, defaultdict(set)
                for r in sub.itertuples():
                    s = r.s if arm == 'real' else rng.choice([m for m in mids if m not in (q, r.s)])
                    for p in lists[s][:K]:
                        for k, smi in children(p, r.mod, r.dir).items():
                            if k not in qkeys:
                                pool.setdefault(k, smi); support[k].add(s)
                arms[arm] = (pool, {k: len(v) for k, v in support.items()})
            yield name, q, labels[q], lists[q], qkeys, arms, sp[sp.molecule_id == q]


def spectra(rows):
    out = []
    for r in rows.itertuples():
        out.append(dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                        prec=float(r.precursor_mz), adduct=r.adduct, mode=r.ionization_mode,
                        instrument=r.instrument_type, ce_ev=[float(x) for x in (r.collision_energy_ev if r.collision_energy_ev is not None else [])],
                        ce_orig=str(r.collision_energy_orig), ce_units=str(r.collision_energy_orig_units)))
    return out


def build():
    OUT.mkdir(exist_ok=True)
    items, meta = [], {}
    for name, q, truth, lst, qkeys, arms, rows in pools():
        own = lst[:9]
        cands = list(dict.fromkeys(own + [s for a in arms.values() for s in a[0].values()]))
        if len(cands) > 400:
            cands = cands[:400]
        items.append(dict(mid=f'{name}|{q}', cands=cands, spectra=spectra(rows)))
        meta[f'{name}|{q}'] = dict(truth=truth, own=own, own_keys=qkeys[:25],
                                   arms={a: dict(pool=p, support=s) for a, (p, s) in arms.items()})
    (OUT / 'in.json').write_text(json.dumps(items))
    (OUT / 'meta.json').write_text(json.dumps(meta))
    print('queries', len(items), 'cands', sum(len(i['cands']) for i in items))


def evaluate():
    meta = json.loads((OUT / 'meta.json').read_text())
    ice = json.loads((OUT / 'out.json').read_text())
    rows = []
    for mid, m in meta.items():
        sc = ice.get(mid, {})
        own_sc = [sc.get(s) for s in m['own']]
        fin = [x for x in own_sc if x is not None]
        if not fin:
            continue
        top, med = max(fin), float(np.median(fin))
        keys = m['own_keys']; truth = m['truth']
        r0 = keys.index(truth) + 1 if truth in keys else 0
        for arm, a in m['arms'].items():
            pool = {k: sc.get(s) for k, s in a['pool'].items()}
            pool = {k: v for k, v in pool.items() if v is not None}
            if not pool:
                continue
            sup = a['support']
            best = max(pool, key=lambda k: pool[k]); best_s = max(pool, key=lambda k: (sup[k], pool[k]))
            rec = dict(mid=mid, arm=arm, base_rank=r0, pool=len(pool), truth_in_pool=truth in pool,
                       pos_ice=(1 + sum(v > pool[truth] for v in pool.values())) if truth in pool else None,
                       pos_sup_ice=(1 + sum((sup[k], v) > (sup[truth], pool[truth]) for k, v in pool.items())) if truth in pool else None,
                       best_ice=pool[best], own_top=top, own_med=med, truth_ice=pool.get(truth))
            for pol, (cand, cond, pos) in {'head2': (best, pool[best] > top + 0.02, 2),
                                            'head2_sup': (best_s, sup[best_s] >= 2 and pool[best_s] > top, 2),
                                            'tail': (best, pool[best] > med, 23)}.items():
                newr = r0
                if cond:
                    new = (keys[:pos - 1] + [cand] + keys[pos - 1:])[:25]
                    newr = new.index(truth) + 1 if truth in new else 0
                rec[pol + '_fire'] = bool(cond); rec[pol + '_rank'] = newr
            rows.append(rec)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / 'ice_pool.csv', index=False)
    res = {}
    for arm, g in D.groupby('arm'):
        t = g[g.truth_in_pool]
        o = dict(queries=len(g), truth_in_pool=len(t), pos_ice_top1=int((t.pos_ice <= 1).sum()), pos_ice_top3=int((t.pos_ice <= 3).sum()),
                 pos_sup_ice_top1=int((t.pos_sup_ice <= 1).sum()), pos_sup_ice_top3=int((t.pos_sup_ice <= 3).sum()))
        for pol in ('head2', 'head2_sup', 'tail'):
            f = g[pol + '_fire']; nr = g[pol + '_rank']
            o[pol] = dict(fired=int(f.sum()), rescues=int(((g.base_rank == 0) & (nr > 0)).sum()),
                          losses=int(((g.base_rank > 0) & (nr == 0)).sum()),
                          delta_rr_sum=round(float((nr.map(rr) - g.base_rank.map(rr)).sum()), 4))
        res[arm] = o
    (OUT / 'ice_pool.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(D[D.truth_in_pool & (D.arm == 'real')].to_string())


if __name__ == '__main__':
    {'build': build, 'eval': evaluate}[sys.argv[1]]()

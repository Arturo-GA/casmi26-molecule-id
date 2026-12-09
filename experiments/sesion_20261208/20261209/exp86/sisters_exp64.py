"""EXP86h: sister children combined with other signals, ON TOP OF Exp64 lists (294 queries with links).

Per query/arm (real sisters, random control sisters): site scores for every child of the sisters' top-5
(also children already present in the list, used as ranker feature). Variants vs Exp64:
  a) best-site child at position 5 if its site score > 2
  b) a) + ICEBERG agreement (child within the ICE top-3 of the pool, exp86/ice/out.json)
  c) positions 10 / 15 with the same filters
Enveda-weighted delta vs Exp64 with family bootstrap CI; rescues, losses, control.
Also writes sister_feat.parquet (molecule_id, metric_key, sis_site, sis_support) for EXP89 (variant d).
"""
import json, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import site_score as S  # noqa: E402
from siblings import PANELS, MODS, canonical  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp85'))
import transport_finales as T  # noqa: E402


def work(task):
    name, q, arm, entries, qspec, sspecs = task
    support, per, smiles = defaultdict(set), {}, {}
    for s, mod, d, plist in entries:
        shift = MODS[mod]
        for adduct, qviews in qspec.items():
            if adduct not in sspecs[s]:
                continue
            sign = 1 if adduct.endswith('+') else -1
            qm, sm = S.merged(qviews), S.merged(sspecs[s][adduct])
            big_spec, small_spec = (qm, sm) if d == 1 else (sm, qm)
            for p in plist:
                for k, (smi, big, M) in S.children_sites(p, mod, d).items():
                    try:
                        frags, _ = S.fragments(big, M)
                    except Exception:
                        continue
                    sc = S.site_score(frags, shift, big_spec, small_spec, sign)
                    smiles.setdefault(k, smi); support[k].add(s)
                    per[(k, s)] = max(per.get((k, s), -1e9), sc)
            break
    scores = defaultdict(float)
    for (k, s), v in per.items():
        scores[k] += v
    return name, q, arm, {k: (scores[k], len(support[k]), smiles[k]) for k in scores}


def tasks():
    L = pd.read_csv(HERE / 'links.csv')
    out = []
    for name, (folder, results) in PANELS.items():
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        lists = {m: s.split(';') for m, s in base.items()}
        spec = S.load_spectra(folder)
        mids = list(lists)
        rng = random.Random(8604)
        for q in mids:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty or q not in spec:
                continue
            for arm in ('real', 'control'):
                entries, sspecs = [], {}
                for r in sub.itertuples():
                    s = r.s if arm == 'real' else rng.choice([m for m in mids if m not in (q, r.s) and m in spec])
                    entries.append((s, r.mod, int(r.dir), lists[s][:5]))
                    sspecs[s] = dict(spec[s])
                if arm == 'control':
                    for s in list(sspecs):
                        if not set(sspecs[s]) & set(spec[q]):
                            sspecs[s] = {next(iter(spec[q])): next(iter(spec[s].values()))}
                out.append((name, q, arm, entries, dict(spec[q]), sspecs))
    return out


def main():
    T_ = tasks()
    with ProcessPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(work, T_, chunksize=2))
    blind = json.loads((ROOT / 'exp64/blind.json').read_bytes())
    ice = json.loads((HERE / 'ice/out.json').read_text())
    labels = {}
    for name, (folder, _) in PANELS.items():
        labels.update({r['molecule_id']: r['truth_metric_key'] for r in json.loads((folder / 'labels.json').read_bytes())})
    feat = []
    rows = defaultdict(dict)
    for name, q, arm, ch in res:
        lst = blind[name][q]['actual']['frnet_ice_tail']
        if arm == 'real':
            for k in lst:
                if k in ch:
                    feat.append(dict(molecule_id=q, metric_key=k, sis_site=ch[k][0], sis_support=ch[k][1]))
        new = {k: v for k, v in ch.items() if k not in lst}
        if not new:
            continue
        best = max(new, key=lambda k: new[k][0])
        bsc = new[best][0]
        isc = ice.get(f'{name}|{q}', {})
        ice_pool = {k: isc.get(v[2]) for k, v in new.items() if isc.get(v[2]) is not None}
        ice_top3 = set(sorted(ice_pool, key=lambda k: -ice_pool[k])[:3])
        rows[(q, arm)].update(best=best, site=bsc, ice_ok=best in ice_top3)
    truth_rank = lambda l, t: l.index(t) + 1 if t in l[:25] else 0
    pub, d294, W = T.build()
    wE = W['Enveda completo (masa, picos, modos, instrumento, vía NP)'] if 'Enveda completo (masa, picos, modos, instrumento, vía NP)' in W else list(W.values())[1]
    out = {}
    lists = {q: blind[p][q]['actual']['frnet_ice_tail'] for p in blind for q in blind[p]}
    for arm in ('real', 'control'):
        for pos in (5, 10, 15):
            for need_ice in (False, True):
                ranks, fired = {}, 0
                for q in d294.index:
                    lst = lists[q]
                    r = rows.get((q, arm))
                    if r and r['site'] > 2 and (r['ice_ok'] or not need_ice):
                        lst = (lst[:pos - 1] + [r['best']] + lst[pos - 1:])[:25]
                        fired += 1
                    ranks[q] = truth_rank(lst, labels[q])
                df = d294.copy()
                df['var_rank'] = pd.Series(ranks)
                key = f'{arm}|pos{pos}|{"site+ICE" if need_ice else "site>2"}'
                s = T.summarize(df, wE, 'var_rank', ref='actual_frnet_ice_tail_rank')
                s['fired'] = fired
                s['sin_rypar'] = T.summarize(df[df.panel != 'rypar'], wE, 'var_rank', ref='actual_frnet_ice_tail_rank')['delta']
                out[key] = s
                print(f"{key:28s} fired {fired:3d} d {s['delta']:+.5f} {s['ci95']} resc {s['rescues']} loss {s['losses']} 1st +{s['first_gain']}/-{s['first_loss']} sinRypar {s['sin_rypar']:+.5f}", flush=True)
    pd.DataFrame(feat).to_parquet(HERE / 'sister_feat.parquet', index=False)
    (HERE / 'sisters_exp64.json').write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()

"""EXP86b: sisters' top-K .531 candidates as parents (not only the first place).

Reuses links.csv. For each miss (truth absent from .531 top 25), children are generated from the
sister's top-K list with the linking modification. Reports coverage (truth among children) and the
pool size, plus a mutual-support score: a child is supported by how many distinct sisters generate it.
Control: same procedure with a random non-linked query's list as 'sister'.
"""
import json, random, sys
from pathlib import Path
from collections import defaultdict

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from siblings import PANELS, children, canonical  # noqa: E402

L = pd.read_csv(HERE / 'links.csv')
Q = pd.read_csv(HERE / 'queries.csv')
rng = random.Random(8602)
out = {}
for K in (1, 3, 5, 10, 25):
    stats = dict(misses_with_sister=0, covered=0, covered_support2=0, covered_top3_by_support=0, pool_median=[],
                 control_covered=0, hits=[])
    for name, (folder, results) in PANELS.items():
        labels = {r['molecule_id']: r for r in json.loads((folder / 'labels.json').read_bytes())}
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        mids = list(base.index)
        for q in Q[(Q.panel == name) & (Q.base_rank == 0)].mid:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty:
                continue
            stats['misses_with_sister'] += 1
            truth = labels[q]['truth_metric_key']
            qlist = {canonical(x) for x in base[q].split(';')}
            support = defaultdict(set)
            ctrl = set()
            for r in sub.itertuples():
                for p in base[r.s].split(';')[:K]:
                    for k in children(p, r.mod, r.dir):
                        if k not in qlist:
                            support[k].add(r.s)
                other = rng.choice([m for m in mids if m not in (q, r.s)])
                for p in base[other].split(';')[:K]:
                    ctrl.update(children(p, r.mod, r.dir))
            stats['pool_median'].append(len(support))
            if truth in support:
                stats['covered'] += 1
                n = len(support[truth])
                rank_by_support = 1 + sum(len(v) > n for v in support.values())
                stats['covered_support2'] += n >= 2
                stats['covered_top3_by_support'] += rank_by_support <= 3
                stats['hits'].append(dict(panel=name, mid=q, support=n, rank_by_support=rank_by_support, pool=len(support)))
            stats['control_covered'] += truth in ctrl
    pm = sorted(stats['pool_median'])
    stats['pool_median'] = pm[len(pm) // 2] if pm else 0
    out[K] = stats
    print(K, {k: v for k, v in stats.items() if k != 'hits'}, flush=True)
(HERE / 'topk_summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

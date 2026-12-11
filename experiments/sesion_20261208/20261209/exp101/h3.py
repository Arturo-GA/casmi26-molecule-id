"""EXP101 H-3 diagnostic: how much of our first places is prior (popularity) rather than spectrum?
Lists: 0.531 final lists of the 294 replays (rypar, ciead, myco) and of the 250 Enveda NP (+ arm1 = FRNet + tail on the NP).
Control A (no spectrum): re-rank each list's top 25 by the PubChem popularity prior alone (pool 'pop', missing = -inf,
ties keep list order). Control B (other spectrum): FRNet head with the spectrum of another query (exp94 h2_ranks donor arm).
Output: exp101/h3.json"""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results/replay_ranked.csv'),
        'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results/replay_ranked.csv'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results/replay_ranked.csv'),
        'np250': ('exp92', 'exp92/np_out/submission_base0531.csv'),
        'np250_arm1': ('exp92', 'exp92/np_out/submission_arm1.csv')}


@lru_cache(None)
def mk(s):
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def main():
    pop = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                      usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
    res = {}
    for name, (ld, lf) in SETS.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
        L = pd.read_csv(ROOT / lf, dtype=str, keep_default_na=False)
        n = top1 = ptop1 = both = rr = prr = cov = 0
        for mid, s in L.itertuples(index=False):
            if mid not in lab:
                continue
            ks = [mk(x) for x in s.split(';')[:25]]
            t = lab[mid]
            p = [pop.get(k, -np.inf) if k else -np.inf for k in ks]
            cov += np.mean([np.isfinite(x) for x in p]) if p else 0
            order = sorted(range(len(ks)), key=lambda i: (-p[i], i))
            pk = [ks[i] for i in order]
            n += 1
            top1 += ks[0] == t; ptop1 += pk[0] == t; both += ks[0] == t and pk[0] == t
            rr += 1 / (ks.index(t) + 1) if t in ks else 0
            prr += 1 / (pk.index(t) + 1) if t in pk else 0
        res[name] = dict(n=n, top1=top1, prior_only_top1=ptop1, top1_also_prior_top1=both,
                         share_of_top1_explainable_by_prior=round(both / max(top1, 1), 3),
                         mrr=round(rr / n, 4), prior_only_mrr=round(prr / n, 4), prior_coverage=round(cov / n, 3))
        print(name, res[name], flush=True)
    h = pd.read_csv(ROOT / 'exp94/h2_ranks.csv')
    for arm, x in h.groupby('arm'):
        res[f'frnet_head_{arm}'] = dict(n=len(x), fr_cur_top1=int((x.fr_cur == 1).sum()), base_top1=int((x.base == 1).sum()),
                                        fr_ens4_top1=int((x.fr_ens4 == 1).sum()))
    print({k: v for k, v in res.items() if k.startswith('frnet')})
    (Path(__file__).with_name('h3.json')).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

"""P17b (exploratory): the DOCLEAD rule on the R10 molecules that look like class 2.

R10 molecules are external MassSpecGym structures: they have public spectra, which the R10 run hid from the pipeline.
The rule excludes challengers that carry PubChem's spectral-library source flag, so an R10 answer with that flag can
never be promoted and, when it leads, it is a leader that a real run would have protected by a library hit. The
closest thing to class 2 inside R10 are the molecules whose ANSWER does not carry the flag. This script splits the
result of rule F (HR in the neural slot, documentation for every candidate) by that flag.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p17b_r10_class2like.py
Output: results/p17b_r10_class2like.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
R10 = HERE.parent / 'r10_r8_confirmation_0479_gpu'
EXT = HERE.parents[1] / 'research' / 'external' / 'pubchem_popularity_prior'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402
import p17_r10_pop as P17  # noqa: E402

TAG = 'hr_final_s0+hr_final_s1'


def main():
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet',
                         columns=['molecule_id', 'smiles', 'metric_key', 'baseline_rank', 'library_max', 'neural_score'])
    hr = pd.read_parquet(OUT / f'r10_scores_{TAG}.parquet', columns=['molecule_id', 'smiles', 'hr_score'])
    ev = ev.merge(hr, on=['molecule_id', 'smiles'], how='left')
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ptab = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'src_spectral_library']).groupby('inchikey14').max()
    keys = set(ev.metric_key.astype(str)) | {d['key'] for d in labels.values()}
    tier = P17.tier_pop(keys - set(ptab.index))
    pop = {**tier, **ptab['pop'].to_dict()}
    ref = set(ptab.index[ptab.src_spectral_library > 0]) | set(P17.TIER_SPEC)
    rows = []
    for mid, g in ev.groupby('molecule_id', sort=False):
        g = g.sort_values('baseline_rank', kind='stable')
        b = np.arange(1, len(g) + 1, dtype=float)
        h = g.hr_score.values.astype(float)
        h = np.where(np.isfinite(h), h, np.nanmin(h) if np.isfinite(h).any() else 0.0)
        n = RF.stable_rank(RF.zscore(g.neural_score.values.astype(float)) / 3 + 2 * RF.zscore(h) / 3).astype(float)
        k = g.metric_key.values
        tkey = labels[mid]['key']
        t = np.flatnonzero(k == tkey)
        rows.append(dict(b=b, n=n, pop=np.array([pop.get(x, 0.0) for x in k]), known=np.array([x in pop for x in k]),
                         has_ref=np.array([x in ref for x in k]), ti=int(t[0]) if len(t) else -1, lib=float(g.library_max.max()),
                         truth_flag=tkey in ref, truth_known=tkey in pop, truth_pop=pop.get(tkey, np.nan)))

    def rule(r, mu, k=5):
        b, n, pp, ti = r['b'], r['n'], r['pop'], r['ti']
        lead_pub = int(np.argmax(1 / (3 + b) + 0.25 / (3 + n)))
        lead = lead_pub
        if r['lib'] < 0.78 and r['known'][lead_pub]:
            s = 1 / (3 + b) + 0.25 / (3 + n) + mu * pp / 20.0
            keep = s[lead_pub]
            s = np.where(r['known'] & ~r['has_ref'] & (b <= k), s, -np.inf)
            s[lead_pub] = keep
            lead = int(np.argmax(s))
        rest = 1 / (3 + b) + 0.75 / (3 + n) + 0.12 * pp / 20.0

        def rr(ld):
            if ti < 0:
                return 0.0
            if ti == ld:
                return 1.0
            m = np.ones(len(b), bool)
            m[ld] = False
            return 1.0 / (2 + int((rest[m] > rest[ti] + 1e-12).sum()))
        return rr(lead) - rr(lead_pub), lead != lead_pub, (lead != lead_pub and ti == lead), (lead != lead_pub and ti == lead_pub)

    tf = np.array([r['truth_flag'] for r in rows])
    inlist = np.array([r['ti'] >= 0 for r in rows])
    print(f"R10 molecules {len(rows)} | answers with the spectral-library flag {int(tf.sum())} | without {int((~tf).sum())} "
          f"| answers with a documentation record {int(sum(r['truth_known'] for r in rows))} | median pop of the answers {np.nanmedian([r['truth_pop'] for r in rows]):.2f}")
    res = {}
    for mu in (0.25, 0.5, 1.0):
        out = [rule(r, mu) for r in rows]
        d = np.array([o[0] for o in out])
        mv = np.array([o[1] for o in out])
        rt = np.array([o[2] for o in out])
        wr = np.array([o[3] for o in out])
        for name, m in (('all', np.ones(len(rows), bool)), ('answer without the flag (class-2-like)', ~tf), ('answer with the flag (hidden class 1)', tf),
                        ('answer without the flag and in the list', ~tf & inlist)):
            dd, ci = RF.paired_ci(d[m])
            res[f'mu {mu} | {name}'] = dict(n=int(m.sum()), delta=dd, ci95=ci, moved=int(mv[m].sum()), right=int(rt[m].sum()), wrong=int(wr[m].sum()))
            print(f"  mu {mu:<4} | {name:42s} n={int(m.sum()):3d} | delta {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | moved {int(mv[m].sum()):3d} right {int(rt[m].sum()):3d} wrong {int(wr[m].sum()):3d}")
    (OUT / 'p17b_r10_class2like.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

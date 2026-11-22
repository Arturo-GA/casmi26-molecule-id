"""P17: a documentation prior at leader level on the REAL pipeline lists (R10).  (protocol addendum P17)

Reference A = public final layer: consensus leader locked; ranks 2-25 by 1/(3+b) + 0.75/(3+n) + 0.12*pop/20.
Variants move the leader to argmax 1/(3+b) + 0.25/(3+n) + mu*pop/20, unprotected (B), only when the molecule's best
library match is below 0.9 (C), and additionally only among the first k of the base order (D).
pop = log1p(substances) + log1p(pubmed) by 14-character key: public pool table, and the public PubChem tier for
candidates outside the pool when its arrays are on disk.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p17_r10_pop.py [HR_TAG]
Output: results/p17_r10_pop.json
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

MUS = [0.06, 0.12, 0.25, 0.5, 1.0, 2.0]


TIER_SPEC = {}                 # {key: 1} for tier compounds with the spectral-library source flag (filled by tier_pop)


def tier_pop(keys):
    """{key: pop} from the public PubChem tier arrays for the given 14-character keys (max over rows of a key)."""
    f = [EXT / n for n in ('pc_ik14.npy', 'pc_lsid.npy', 'pc_lpmid.npy')]
    if not all(p.is_file() for p in f) or any(Path(str(p) + '.kaggle-partial').exists() for p in f):   # missing or still downloading
        return None
    ik = np.load(f[0], mmap_mode='r')
    ls = np.load(f[1], mmap_mode='r')
    lp = np.load(f[2], mmap_mode='r')
    sm = np.load(EXT / 'pc_src_mask.npy', mmap_mode='r') if (EXT / 'pc_src_mask.npy').is_file() else None
    want = np.array(sorted(keys), dtype=ik.dtype)
    out = {}
    for s in range(0, len(ik), 4_000_000):
        blk = np.asarray(ik[s:s + 4_000_000])
        hit = np.flatnonzero(np.isin(blk, want))
        if len(hit):
            kk = blk[hit]
            pp = np.asarray(ls[s:s + 4_000_000])[hit].astype(np.float64) + np.asarray(lp[s:s + 4_000_000])[hit].astype(np.float64)
            ff = (np.asarray(sm[s:s + 4_000_000])[hit].astype(np.int64) & 1) if sm is not None else np.zeros(len(hit), np.int64)
            for k, v, fl in zip(kk, pp, ff):
                k = k.decode() if isinstance(k, bytes) else str(k)
                if v > out.get(k, -1.0):
                    out[k] = float(v)
                if fl:
                    TIER_SPEC[k] = 1
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet',
                         columns=['molecule_id', 'smiles', 'metric_key', 'baseline_rank', 'library_max', 'neural_score', 'pubchem_rank', 'main_rank'])
    if tag:                                              # HR in the neural slot with the adopted mix (kit 1/3 + HR 2/3)
        hr = pd.read_parquet(OUT / f'r10_scores_{tag}.parquet', columns=['molecule_id', 'smiles', 'hr_score'])
        ev = ev.merge(hr, on=['molecule_id', 'smiles'], how='left')
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ptab = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'src_spectral_library']).groupby('inchikey14').max()
    pool = ptab['pop']
    keys = set(ev.metric_key.astype(str)) | {d['key'] for d in labels.values()}
    ev['pop_pool'] = pool.reindex(ev.metric_key.values).values
    tier = tier_pop(keys - set(pool.index))
    ev['in_pool'] = ev.pop_pool.notna()
    ev['has_ref'] = ptab['src_spectral_library'].reindex(ev.metric_key.values).fillna(0).values > 0   # public reference spectra (PubChem source flag)
    ev['pop_tier'] = np.nan if tier is None else ev.metric_key.map(tier).values
    ev['pop_all'] = ev.pop_pool.fillna(ev.pop_tier)
    ev['has_ref'] = ev.has_ref.values | (~ev.in_pool.values & ev.metric_key.isin(set(TIER_SPEC)).values)   # as the notebook: pool flag, else tier flag
    truth = pd.Series({m: d['key'] for m, d in labels.items()})
    tpool = pool.reindex(truth.values)
    print(f"candidates {len(ev)} | in the pool table {ev.in_pool.mean():.3f} | with pop from pool or tier {ev.pop_all.notna().mean():.3f} | "
          f"truths in the pool table {tpool.notna().mean():.3f}" + ('' if tier is None else f" | truths with pop (pool or tier) {np.mean([(k in pool.index) or (k in tier) for k in truth.values]):.3f}"))
    res = {'tier_available': tier is not None, 'hr_tag': tag}
    for src in (['pop_pool'] if tier is None else ['pop_pool', 'pop_all']):
        rows = []
        for mid, g in ev.groupby('molecule_id', sort=False):
            g = g.sort_values('baseline_rank', kind='stable')
            b = np.arange(1, len(g) + 1, dtype=float)
            ns = RF.zscore(g.neural_score.values.astype(float))
            if tag:
                h = g.hr_score.values.astype(float)
                h = np.where(np.isfinite(h), h, np.nanmin(h) if np.isfinite(h).any() else 0.0)
                ns = ns / 3 + 2 * RF.zscore(h) / 3
            n = RF.stable_rank(ns).astype(float)          # 1 = best neural score
            pop = np.nan_to_num(g[src].values.astype(float), nan=0.0)
            known = np.isfinite(g[src].values.astype(float))          # has a documentation record in this source
            t = np.flatnonzero(g.metric_key.values == labels[mid]['key'])
            rows.append(dict(mid=mid, split=labels[mid]['split'], b=b, n=n, pop=pop, known=known, has_ref=g.has_ref.values.astype(bool),
                             ti=int(t[0]) if len(t) else -1,
                             lib=float(g.library_max.max())))

        def rr_rule(r, mu, protect, topk, both_known=False, gate=0.9, no_ref=False):
            b, n, pop, ti = r['b'], r['n'], r['pop'], r['ti']
            lead_pub = int(np.argmax(1 / (3 + b) + 0.25 / (3 + n)))
            lead = lead_pub
            if mu is not None and not (protect and r['lib'] >= gate) and not (both_known and not r['known'][lead_pub]):
                s = 1 / (3 + b) + 0.25 / (3 + n) + mu * pop / 20.0
                if both_known:                                   # only documented candidates may challenge a documented leader
                    s = np.where(r['known'], s, -np.inf)
                if no_ref:                                       # challengers with public reference spectra are excluded
                    keep = s[lead_pub]
                    s = np.where(r['has_ref'], -np.inf, s)
                    s[lead_pub] = keep
                if topk:
                    s = np.where(b <= topk, s, -np.inf)
                    s[lead_pub] = (1 / (3 + b) + 0.25 / (3 + n) + mu * pop / 20.0)[lead_pub]
                lead = int(np.argmax(s))
            if ti < 0:
                return 0.0, lead != lead_pub, False, False
            if ti == lead:
                return 1.0, lead != lead_pub, lead != lead_pub, False
            rest = 1 / (3 + b) + 0.75 / (3 + n) + 0.12 * pop / 20.0
            m = np.ones(len(b), bool)
            m[lead] = False
            rank = 2 + int((rest[m] > rest[ti] + 1e-12).sum())
            return 1.0 / rank, lead != lead_pub, False, (ti == lead_pub and lead != lead_pub)

        split = np.array([r['split'] for r in rows])
        cal, conf = split != 'confirmation', split == 'confirmation'
        A = np.array([rr_rule(r, None, False, 0)[0] for r in rows])
        frozen = np.array([(1.0 / (r['ti'] + 1)) if r['ti'] >= 0 else 0.0 for r in rows])
        print(f"== pop source: {src} | frozen order MRR {frozen.mean():.4f} | reference A (public final layer) {A.mean():.4f} "
              f"(calibration {A[cal].mean():.4f}, confirmation {A[conf].mean():.4f}; n {int(cal.sum())}/{int(conf.sum())})")
        table = {}
        for name, protect, topk, bk, gate, nr_ in (('B free', False, 0, False, 0.9, False), ('C library-protected', True, 0, False, 0.9, False),
                                                   ('D protected, top 3', True, 3, False, 0.9, False), ('D protected, top 5', True, 5, False, 0.9, False),
                                                   ('E protected, top 5, both documented', True, 5, True, 0.9, False),
                                                   ('E protected, top 3, both documented', True, 3, True, 0.9, False),
                                                   ('F = DOCLEAD probe (gate .78, top 5, both documented, challenger without references)', True, 5, True, 0.78, True)):
            for mu in MUS:
                out = [rr_rule(r, mu, protect, topk, bk, gate, nr_) for r in rows]
                v = np.array([o[0] for o in out])
                moved = np.array([o[1] for o in out])
                right = np.array([o[2] for o in out])
                wrong = np.array([o[3] for o in out])
                d_all, ci_all = RF.paired_ci(v - A)
                d_conf, ci_conf = RF.paired_ci(v[conf] - A[conf])
                table[(name, mu)] = dict(cal=float((v - A)[cal].mean()), conf=d_conf, conf_ci=ci_conf, all=d_all, all_ci=ci_all,
                                         moved=int(moved.sum()), right=int(right.sum()), wrong=int(wrong.sum()),
                                         moved_conf=int(moved[conf].sum()), right_conf=int(right[conf].sum()), wrong_conf=int(wrong[conf].sum()))
                t = table[(name, mu)]
                print(f"  {name:22s} mu {mu:<5} | calibration {t['cal']:+.4f} | confirmation {t['conf']:+.4f} [{t['conf_ci'][0]:+.4f},{t['conf_ci'][1]:+.4f}] | "
                      f"all {t['all']:+.4f} [{t['all_ci'][0]:+.4f},{t['all_ci'][1]:+.4f}] | leaders moved {t['moved']} right {t['right']} wrong {t['wrong']}")
        best = max(table, key=lambda k: table[k]['cal'])
        print(f"  selected on calibration: {best[0]} mu {best[1]} -> confirmation {table[best]['conf']:+.4f} "
              f"[{table[best]['conf_ci'][0]:+.4f},{table[best]['conf_ci'][1]:+.4f}] (moved {table[best]['moved_conf']}, right {table[best]['right_conf']}, wrong {table[best]['wrong_conf']})")
        res[src] = dict(frozen=float(frozen.mean()), reference_A=float(A.mean()), reference_A_confirmation=float(A[conf].mean()),
                        rules={f'{k[0]} | mu {k[1]}': v for k, v in table.items()}, selected=f'{best[0]} | mu {best[1]}')
    (OUT / ('p17_r10_pop.json' if not tag else f'p17_r10_pop_{tag}.json')).write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

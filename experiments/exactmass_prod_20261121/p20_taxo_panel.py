"""P20 (exploratory): taxonomic co-occurrence across the molecules of one test set.

Idea: the test molecules come from a limited set of extracts, so their answers share producing organisms. A candidate
reported in the families/genera that the OTHER molecules of the set point to is more likely to be the answer. Public
notebooks use chemical classes and LOTUS reference counts, not this.
Proxy set: the natural-product panel (enveda-np-examples), candidates and scores as in P16. Organism table: the public
LOTUS structure-genus table (ik14, kingdom, family, genus).
  1. Are the panel answers taxonomically concentrated compared with random LOTUS natural products?
  2. Leave-one-out prior with the families of the other ANSWERS (oracle: upper bound).
  3. Same prior built from the other molecules' PREDICTED leaders (what a notebook can do), with a permutation control.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p20_taxo_panel.py HR_NAME
Output: results/p20_taxo_panel.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402

LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
MU = 4.0            # documentation weight used with the z-scored scorer (P16: fixed, not fitted here)


def main():
    name = sys.argv[1]
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    pairs['HR'] = np.load(OUT / f'{name}_pairs.npy')
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    ids = pd.read_parquet(EXT / 'fold_safe_fpnet_meta' / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'fold_safe_fpnet_meta' / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['ab_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)[['ab_full']].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key', 'HR']], on=['molecule', 'scorer_key'], how='inner')
    pop = pd.read_csv(EXT / 'pubchem_popularity_prior' / 'pool_popularity.csv', usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max()
    e['pop'] = pop.reindex(e.scorer_key.values).fillna(0.0).values
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
    tax = pd.read_parquet(EXT / 'np_knowledge_table' / 'lotus_structure_genus.parquet')
    fam_of = tax.groupby('ik14').family.agg(lambda x: frozenset(v for v in x if isinstance(v, str)))
    gen_of = tax.groupby('ik14').genus.agg(lambda x: frozenset(v for v in x if isinstance(v, str)))
    groups = [g.reset_index(drop=True) for _, g in e.groupby('molecule', sort=True)]
    mols = [g.molecule.iloc[0] for g in groups]
    empty = frozenset()
    fams = [[fam_of.get(k, empty) for k in g.scorer_key] for g in groups]
    gens = [[gen_of.get(k, empty) for k in g.scorer_key] for g in groups]
    ti = [int(np.flatnonzero(g.is_true.values)[0]) for g in groups]
    t_fam = [fams[i][ti[i]] for i in range(len(groups))]
    t_gen = [gens[i][ti[i]] for i in range(len(groups))]
    cov_t = np.mean([len(f) > 0 for f in t_fam])
    cov_c = np.mean([len(f) > 0 for fl in fams for f in fl])
    print(f'panel molecules {len(groups)} | answers with a LOTUS organism record {cov_t:.3f} | candidates with one {cov_c:.3f}')
    res = {'n': len(groups), 'answers_with_record': float(cov_t), 'candidates_with_record': float(cov_c)}
    # 1. concentration: how often does another answer of the set share a family / genus? against random LOTUS structures
    cf = Counter(f for fs in t_fam for f in fs)
    cg = Counter(g_ for gs in t_gen for g_ in gs)
    share_f = np.mean([any(cf[f] > 1 for f in fs) for fs in t_fam if fs])
    share_g = np.mean([any(cg[g_] > 1 for g_ in gs) for gs in t_gen if gs])
    rng = np.random.default_rng(0)
    all_keys = fam_of.index.values
    rf, rg = [], []
    n_rec = sum(len(f) > 0 for f in t_fam)
    for _ in range(200):
        pick = rng.choice(all_keys, n_rec, replace=False)
        ff = [fam_of[k] for k in pick]
        gg = [gen_of[k] for k in pick]
        c1 = Counter(f for fs in ff for f in fs)
        c2 = Counter(g_ for gs in gg for g_ in gs)
        rf.append(np.mean([any(c1[f] > 1 for f in fs) for fs in ff if fs]))
        rg.append(np.mean([any(c2[g_] > 1 for g_ in gs) for gs in gg if gs]))
    print(f'answers sharing a FAMILY with another answer of the set: {share_f:.3f} (random LOTUS sets of the same size: {np.mean(rf):.3f} +- {np.std(rf):.3f})')
    print(f'answers sharing a GENUS  with another answer of the set: {share_g:.3f} (random: {np.mean(rg):.3f} +- {np.std(rg):.3f})')
    print('most frequent families among the answers:', cf.most_common(8))
    res['concentration'] = dict(share_family=float(share_f), random_family=float(np.mean(rf)), share_genus=float(share_g), random_genus=float(np.mean(rg)),
                                top_families=cf.most_common(12), top_genera=cg.most_common(12))

    z = RF.zscore
    base_fns = {'A+B': lambda g: z(g.ab_full.values), 'A+B + pop': lambda g: z(g.ab_full.values) + MU * g['pop'].values / 20.0,
                'A+B + HR + pop': lambda g: z(g.ab_full.values) + z(g.HR.values) + MU * g['pop'].values / 20.0}

    def rr_of(scores):
        out = []
        for g, s, t in zip(groups, scores, ti):
            rank = 1 + (s > s[t] + 1e-12).sum() + ((np.abs(s - s[t]) <= 1e-12).sum() - 1) / 2
            out.append(1 / rank if rank <= 25 else 0.0)
        return np.array(out)

    def tax_scores(ref_f, ref_g, w_g=1.0, perm=None):
        """per query: log1p of how many OTHER set members point to one of the candidate's families (+ genera)."""
        cf_all = Counter(f for fs in ref_f for f in fs)
        cg_all = Counter(g_ for gs in ref_g for g_ in gs)
        if perm is not None:                              # control: the same counts attached to random families / genera
            kf = list(cf_all)
            kg = list(cg_all)
            cf_all = Counter(dict(zip(kf, perm.permutation([cf_all[k] for k in kf]))))
            cg_all = Counter(dict(zip(kg, perm.permutation([cg_all[k] for k in kg]))))
        out = []
        for i in range(len(groups)):
            s = np.zeros(len(groups[i]))
            for j, (fs, gs) in enumerate(zip(fams[i], gens[i])):
                a = max((cf_all[f] - (1 if f in ref_f[i] else 0) for f in fs), default=0)
                b = max((cg_all[g_] - (1 if g_ in ref_g[i] else 0) for g_ in gs), default=0)
                s[j] = np.log1p(max(a, 0)) + w_g * np.log1p(max(b, 0))
            out.append(s)
        return out

    def crossfit(base, tsc):
        tab = {lam: rr_of([b + lam * t for b, t in zip(base, tsc)]) for lam in LAMS}
        cv = []
        for rep in range(20):
            perm = np.random.default_rng(100 + rep).permutation(len(groups))
            dl = np.zeros(len(groups))
            for f in range(5):
                te = perm[f::5]
                trn = np.setdiff1d(perm, te)
                best = max(LAMS, key=lambda L: tab[L][trn].mean())
                dl[te] = tab[best][te] - tab[0.0][te]
            cv.append(dl)
        dd, ci = RF.paired_ci(np.mean(cv, axis=0))
        bl = max(LAMS, key=lambda L: tab[L].mean())
        return dict(base=float(tab[0.0].mean()), base_top1=float((tab[0.0] == 1).mean()), best_lambda=bl, best=float(tab[bl].mean()),
                    best_top1=float((tab[bl] == 1).mean()), crossfit_delta=dd, ci95=ci)

    for label, fn in base_fns.items():
        base = [np.asarray(fn(g), float) for g in groups]
        lead = [int(np.argmax(b)) for b in base]
        variants = {
            'oracle (families and genera of the other ANSWERS)': tax_scores(t_fam, t_gen),
            'predicted leaders of the other molecules': tax_scores([fams[i][lead[i]] for i in range(len(groups))], [gens[i][lead[i]] for i in range(len(groups))]),
            'control: predicted leaders, counts on random families': tax_scores([fams[i][lead[i]] for i in range(len(groups))],
                                                                                 [gens[i][lead[i]] for i in range(len(groups))], perm=np.random.default_rng(7)),
        }
        res[label] = {}
        for vname, tsc in variants.items():
            r = crossfit(base, tsc)
            res[label][vname] = r
            print(f"{label:16s} {r['base']:.4f}/{r['base_top1']:.3f} | {vname:54s} best lam {r['best_lambda']:<4} -> {r['best']:.4f}/{r['best_top1']:.3f} "
                  f"| crossfit {r['crossfit_delta']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]")
    (OUT / 'p20_taxo_panel.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

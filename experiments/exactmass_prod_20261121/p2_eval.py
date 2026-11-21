"""P2: natural-product panel gate (and own-bench recap) for the P1 runs.

Panel gate = cached scores of the public fold-safe FPNet (fold-0 model, never saw the 250 panel molecules) on the
panel candidates with a published identity; my scores are joined on (molecule, candidate key), exactly as S11.
For every score column x:  x alone;  FPNet + lambda*z(x) with cross-fitted lambda;  and the public consensus rule
(leader-safe RRF) with the FPNet order as baseline and x (alone or mixed with the public-recipe scorer) as the
neural score.

    .venv\\Scripts\\python.exe -I -B experiments\\exactmass_prod_20261121\\p2_eval.py NAME [NAME ...]
Output: results/p2_gate.json (merged across calls), table on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'fold_safe_fpnet_meta'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402

LAMS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
OLD = ['SPEC_KIT', 'SPEC_HRALL', 'SPEC_HRALL2']


def main():
    names = sys.argv[1:]
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    old = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c'] + OLD)
    assert (old.q.values == pairs.q.values).all() and (old.c.values == pairs.c.values).all()
    for c in OLD:
        pairs[c] = old[c].values
    for n in names:
        pairs[n] = np.load(OUT / f'{n}_pairs.npy')
    cols = OLD + names
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)['fold0_full'].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key'] + cols],
                on=['molecule', 'scorer_key'], how='inner')
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
    groups = [g for _, g in e.groupby('molecule', sort=True)]
    print('panel molecules', len(groups), 'mean candidates', round(len(e) / len(groups), 1))

    def rr_scores(fn):
        """fn(group) -> score array; reciprocal rank of the truth by score (ties: half credit positions)."""
        out = []
        for g in groups:
            s = np.asarray(fn(g), float)
            t = s[g.is_true.values][0]
            rank = 1 + (s > t + 1e-12).sum() + ((np.abs(s - t) <= 1e-12).sum() - 1) / 2
            out.append(1 / rank if rank <= 25 else 0.0)
        return np.array(out)

    def rr_order(fn):
        """fn(group) -> order (indices into the FPNet-sorted group); reciprocal rank of the truth in that order."""
        out = []
        for g in groups:
            g = g.sort_values('fold0_full', ascending=False, kind='stable')
            out.append(RF.rr_at25(fn(g), int(np.flatnonzero(g.is_true.values)[0])))
        return np.array(out)

    base = rr_scores(lambda g: g.fold0_full.values)
    res = {'n': len(groups), 'fpnet': dict(mrr=float(base.mean()), top1=float((base == 1).mean()))}
    print(f"FPNet fold-0 alone: MRR {base.mean():.4f} top1 {(base == 1).mean():.3f}")
    kit_cons = rr_order(lambda g: RF.leader_safe_order(RF.zscore(g.SPEC_KIT.values)))
    for c in cols:
        alone = rr_scores(lambda g: g[c].values)
        rr = {lam: rr_scores(lambda g: RF.zscore(g.fold0_full.values) + lam * RF.zscore(g[c].values)) for lam in LAMS}
        cv = []
        for rep in range(20):
            perm = np.random.default_rng(100 + rep).permutation(len(groups))
            dl = np.zeros(len(groups))
            for f in range(5):
                te = perm[f::5]
                trn = np.setdiff1d(perm, te)
                best = max(LAMS, key=lambda L: rr[L][trn].mean())
                dl[te] = rr[best][te] - base[te]
            cv.append(dl)
        cvm = np.mean(cv, axis=0)
        d_cf, ci_cf = RF.paired_ci(cvm)
        bl = max(LAMS, key=lambda L: rr[L].mean())
        cons = rr_order(lambda g: RF.leader_safe_order(RF.zscore(g[c].values)))
        cons_mix = rr_order(lambda g: RF.leader_safe_order(0.5 * RF.zscore(g.SPEC_KIT.values) + 0.5 * RF.zscore(g[c].values)))
        cons_bold = rr_order(lambda g: RF.leader_safe_order(RF.zscore(g[c].values), 1.0, 1.0))
        grid = {f'{wt}/{wm}': RF.paired_ci(rr_order(lambda g: RF.leader_safe_order(RF.zscore(g[c].values), wt, wm)) - kit_cons)
                for wt, wm in ((0.25, 0.75), (0.5, 0.75), (0.75, 0.75), (1.0, 0.75), (2.0, 0.75), (1.0, 1.0))}
        d_c, ci_c = RF.paired_ci(cons - base)
        d_k, ci_k = RF.paired_ci(cons - kit_cons)
        d_m, ci_m = RF.paired_ci(cons_mix - kit_cons)
        d_b, ci_b = RF.paired_ci(cons_bold - base)
        res[c] = dict(alone_mrr=float(alone.mean()), alone_top1=float((alone == 1).mean()),
                      by_lambda={str(l): float(rr[l].mean()) for l in LAMS}, best_lambda=bl,
                      best_top1=float((rr[bl] == 1).mean()), crossfit_delta=d_cf, crossfit_ci=ci_cf,
                      up_down_best=[int((rr[bl] > base + 1e-9).sum()), int((rr[bl] < base - 1e-9).sum())],
                      consensus_mrr=float(cons.mean()), consensus_delta_vs_fpnet=d_c, consensus_ci=ci_c,
                      consensus_delta_vs_kit=d_k, consensus_vs_kit_ci=ci_k,
                      consensus_mix_delta_vs_kit=d_m, consensus_mix_vs_kit_ci=ci_m,
                      bold_delta_vs_fpnet=d_b, bold_ci=ci_b,
                      rule_grid_x_in_slot_vs_kit_in_slot={k: dict(delta=v[0], ci95=v[1]) for k, v in grid.items()})
        print(f"{'':22s} x in slot vs kit in slot, by rule w_top/w_mid: " + '  '.join(f'{k}: {v[0]:+.4f}' for k, v in grid.items()))
        print(f"{c:22s} alone {alone.mean():.4f}/{(alone == 1).mean():.3f} | FPNet+lam*x best {bl}: {rr[bl].mean():.4f} "
              f"top1 {(rr[bl] == 1).mean():.3f} | crossfit {d_cf:+.4f} [{ci_cf[0]:+.4f},{ci_cf[1]:+.4f}]")
        print(f"{'':22s} consensus(.25/.75) {cons.mean():.4f} vs FPNet {d_c:+.4f} [{ci_c[0]:+.4f},{ci_c[1]:+.4f}] | vs kit-in-slot "
              f"{d_k:+.4f} [{ci_k[0]:+.4f},{ci_k[1]:+.4f}] | kit+x halves vs kit {d_m:+.4f} [{ci_m[0]:+.4f},{ci_m[1]:+.4f}] | "
              f"bold(1/1) vs FPNet {d_b:+.4f} [{ci_b[0]:+.4f},{ci_b[1]:+.4f}]")
    path = OUT / 'p2_gate.json'
    allres = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    allres.update(res)
    path.write_text(json.dumps(allres, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

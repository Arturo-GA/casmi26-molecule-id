"""C10g: gated 'seen in FPNet training' penalty with a class-1 loss simulation (sigbench_20261202).

Why: mx_seen (C10) gave ISO+ P +0.133 and TOP P +0.011 with zero losses, but the bench cannot lose by
construction: the fold-safe FPNet never saw the query identity in any scenario. In the real test the public FPNet
saw every train structure, so class-2/3 answers are unseen while class-1 answers (public reference spectra, i.e.
present in train.parquet) are seen. A seen penalty therefore helps class 2 and hurts class 1 unless it is switched
off when the query has a strong library match (class 1 has its own reference spectra).

Design (TOP view: top-30 of the inflated base, library features included, S1 + S2):
  seen_real   seen flag of the bench, but the truth of every S1 query is marked seen (class-1 simulation;
              pessimistic: the real class-1 truth would also carry the FPNet memorisation boost, absent here)
  gate g_q    query-level library strength: max over the query's candidates of a library feature (lib_max,
              lib_cos, lib_grp_max); the penalty is applied only when g_q < tau
  score       z(base) - lam * seen_real * 1[g_q < tau]       (fixed penalty in within-query z units)
  selection   (lam, tau, gate feature) by nested CV on F identity folds; objective = class-weighted MRR
              0.26 * MRR(S1) + 0.74 * MRR(S2) (16 / 45 class mix among solvable queries); P uses the choice on all F
  report      paired bootstrap per panel/scenario; expected LB change 0.16 * dS1 + 0.45 * dS2 on P (class 3 ~ 0)
Also reported: the ungated penalty (tau = inf) under the same loss simulation, and the reference without the
simulation (truth never seen) to reproduce the earlier TOP number.
Sensitivity (--param boosts): the real class-1 truth also carries the FPNet memorisation boost that seen decoys
have in the bench; delta (within-query z units of the base) is added to every S1 truth, in the baseline and in the
penalised score alike. The bench estimate of the boost (z(base) of seen minus unseen decoys at matched Tanimoto
to the truth, S2 queries) is printed to anchor delta.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
import bench as B  # noqa: E402
import signals_misc as sm  # noqa: E402
from run_wave1 import topk_mask  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'seen_gate'
OUT.mkdir(parents=True, exist_ok=True)
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
GATE_FEATS = [x for x in str(PARAMS.get('gates', 'lib_max,lib_cos,lib_grp_max')).split(',') if x]
TAU_Q = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)   # quantiles of g_q over F queries; 1.01 = no gate
W1 = float(PARAMS.get('w_s1', 0.26))
BOOSTS = [float(x) for x in str(PARAMS.get('boosts', '0,0.25,0.5,1')).split(',') if x]


def weighted_obj(rr, qids, scen):
    s = scen.reindex(qids)
    a = rr.reindex(s[s == 'S1'].index).mean() if (s == 'S1').any() else 0.0
    b = rr.reindex(s[s == 'S2'].index).mean() if (s == 'S2').any() else 0.0
    return W1 * a + (1 - W1) * b


def main():
    t0 = time.time()
    q, c, feats = B.load()
    base = B.base_scores(q, c, feats)
    mt = topk_mask(c, base, 30)
    seen = sm.seen_flag(q, c)
    c = c.loc[mt].reset_index(drop=True)
    seen = seen[mt]
    base = base[mt]
    qi = q.set_index('qid')
    scen_c = qi.scenario.reindex(c.qid.values).values
    truth = c.is_truth.values.astype(bool)
    seen_real = seen.copy()
    seen_real[truth & (scen_c == 'S1')] = 1.0
    print(f'TOP rows {len(c)}, seen share {seen.mean():.3f}; S1 truths in TOP marked seen: '
          f'{int((truth & (scen_c == "S1")).sum())}', flush=True)
    qid = c.qid.values
    zb = B.zscore_within(qid, base)
    panel_q, fold_q, scen_q = qi.panel, qi.grp_fold, qi.scenario
    F = panel_q[panel_q != 'P'].index
    Pq = panel_q[panel_q == 'P'].index
    rr0 = B.rr_per_query(qid, zb, truth, all_qids=q.qid.values)

    # per-query gate values
    gates = {}
    for gf in GATE_FEATS:
        if gf not in c:
            print('missing gate feature', gf); continue
        gq = pd.Series(c[gf].values.astype(np.float64)).groupby(qid).max()
        gates[gf] = gq.reindex(q.qid.values).fillna(-np.inf)
        d = pd.DataFrame({'g': gates[gf], 'scen': scen_q.reindex(q.qid.values).values,
                          'panel': panel_q.reindex(q.qid.values).values})
        print(f'gate {gf}: median S1 {d[d.scen == "S1"].g.median():.3f}  S2 {d[d.scen == "S2"].g.median():.3f}  '
              f'(P S1 {d[(d.scen == "S1") & (d.panel == "P")].g.median():.3f}, '
              f'P S2 {d[(d.scen == "S2") & (d.panel == "P")].g.median():.3f})', flush=True)

    def run(sflag, label, gate_list, zb=zb, rr0=rr0):
        allr = {}
        for gf in gate_list:
            gq = gates[gf]
            taus = sorted(set(float(np.quantile(gq.reindex(F).values[np.isfinite(gq.reindex(F).values)], min(t, 1.0)))
                              + (1e9 if t > 1 else 0.0) for t in TAU_Q))
            gc = gq.reindex(qid).values
            for tau in taus:
                on = (gc < tau).astype(np.float64)
                for lam in LAMS:
                    key = (gf, tau, lam)
                    if lam == 0.0:
                        key = ('none', 0.0, 0.0)
                        if key in allr:
                            continue
                    allr[key] = B.rr_per_query(qid, zb - lam * sflag * on, truth, all_qids=q.qid.values)
        chosen = pd.Series(index=q.qid.values, dtype=object)
        picks = {}
        for k in range(5):
            trq = [i for i in F if fold_q[i] != k]; teq = [i for i in F if fold_q[i] == k]
            best = max(allr, key=lambda kk: weighted_obj(allr[kk], trq, scen_q))
            picks[k] = best
            for i in teq:
                chosen[i] = best
        bestF = max(allr, key=lambda kk: weighted_obj(allr[kk], list(F), scen_q))
        for i in Pq:
            chosen[i] = bestF
        rr = pd.Series({i: allr[chosen[i]][i] for i in q.qid.values})
        d = B.paired_delta(q, rr0, rr)
        dd = {x['panel'] + x['scenario']: x for x in d.to_dict('records')}
        net = 0.0
        if 'PS1' in dd and 'PS2' in dd:
            net = 0.16 * dd['PS1']['delta'] + 0.45 * dd['PS2']['delta']
        print(f'[{label}] F choice {bestF}  fold picks {list(picks.values())}', flush=True)
        print('   ' + ' | '.join(
            f"{p} {dd[p]['mrr_a']:.4f}->{dd[p]['mrr_b']:.4f} ({dd[p]['delta']:+.4f} [{dd[p]['lo']:+.4f},{dd[p]['hi']:+.4f}] "
            f"{dd[p]['rescues']}/{dd[p]['losses']})" for p in ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL'] if p in dd)
            + f' | expected LB 0.16*dPS1+0.45*dPS2 = {net:+.4f}', flush=True)
        # P-panel grid for the chosen gate feature (diagnostic only, not used for selection)
        grid = []
        for kk, v in allr.items():
            vv = v.reindex(Pq)
            s = scen_q.reindex(Pq)
            grid.append(dict(gate=kk[0], tau=kk[1], lam=kk[2],
                             PS1=float(vv[s == 'S1'].mean()), PS2=float(vv[s == 'S2'].mean()),
                             F_obj=float(weighted_obj(v, list(F), scen_q))))
        return d, bestF, picks, net, pd.DataFrame(grid)

    # bench estimate of the memorisation boost in z(base) units (decoys of S2 queries, matched Tanimoto to truth)
    try:
        import signals_fp as sp
        bits = str(HERE / 'data' / 'aux' / 'fp_bits.npy'); nb = len(np.load(bits))
        uniq = pd.unique(c.smiles.values)
        fpk, _ = sp.fingerprints(list(uniq), bits, str(HERE / 'data' / 'signals'), workers=4)
        sidx = pd.Series(np.arange(len(uniq)), index=uniq)
        tan = np.full(len(c), np.nan)
        for qq, g in c.groupby('qid'):
            t = g.is_truth.values
            if not t.any():
                continue
            Fm = np.unpackbits(fpk[sidx.reindex(g.smiles.values).values], axis=1)[:, :nb].astype(np.float32)
            ft = Fm[np.flatnonzero(t)[0]]; inter = Fm @ ft
            tan[g.index.values] = inter / np.maximum(Fm.sum(1) + ft.sum() - inter, 1e-9)
        dd = pd.DataFrame({'zb': zb, 'seen': seen, 'tan': tan, 'scen': scen_c,
                           'panel': qi.panel.reindex(qid).values})[(~truth) & (scen_c == 'S2')]
        dd['bin'] = pd.cut(dd.tan, [0, .2, .3, .4, .5, .6, .8, 1.0], include_lowest=True)
        gaps = {}
        for pan in ['F1', 'F2', 'P']:
            x = dd[dd.panel == pan]
            m = x.groupby(['bin', 'seen'], observed=True).zb.mean().unstack('seen')
            n = x.groupby('bin', observed=True).size()
            m = m.dropna()
            gaps[pan] = float(((m[1.0] - m[0.0]) * n.reindex(m.index)).sum() / n.reindex(m.index).sum())
        print('memorisation boost of seen decoys, z(base) units at matched Tanimoto:',
              {k: round(v, 3) for k, v in gaps.items()}, flush=True)
    except Exception as e:  # noqa: BLE001
        gaps = {'error': str(e)}
        print('boost estimate failed:', e, flush=True)

    rows, out = [], {'boost_estimate': gaps}
    gl = [g for g in GATE_FEATS if g in gates]
    s1t = (truth & (scen_c == 'S1')).astype(np.float64)
    runs = [(seen, 'reference_truth_never_seen', 0.0)] + [(seen_real, f'class1_simulation_boost{b:g}', b) for b in BOOSTS]
    for sflag, label, b in runs:
        zb_b = zb + b * s1t
        rr0_b = B.rr_per_query(qid, zb_b, truth, all_qids=q.qid.values)
        for glist, glabel in [([gl[0]], f'gate_{gl[0]}'), (gl, 'gate_any')]:
            d, bestF, picks, net, grid = run(sflag, f'{label}/{glabel}', glist, zb=zb_b, rr0=rr0_b)
            for rec in d.to_dict('records'):
                rows.append(dict(sim=label, boost=b, gate=glabel, choice=str(bestF), net=net, **rec))
            out[f'{label}/{glabel}'] = dict(choice=str(bestF), picks={str(k): str(v) for k, v in picks.items()}, net=net)
            grid.to_csv(OUT / f'grid_{label}_{glabel}.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'seen_gate.csv', index=False)
    json.dump({'summary': out, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=str)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

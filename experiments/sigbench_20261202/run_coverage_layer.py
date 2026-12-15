"""Robustness of the protected isomer layer to partial pool coverage (sigbench_20261202, Enmienda 20).

In the public 0.520 only part of the same-formula group members exist in the Engine 1 pool (rank 1: 12/12; ranks
2-5: 35 %; 6-10: 54 %; 11-25: 77 %). Members outside the pool have no engine features, no IR2L and no lib_max, and
keep their slot (Enmienda 19). This script draws that coverage on the bench and measures what is left of the layer:
  * S2 queries scored by the ICE+GL kernels: r1 = base -> cell 36 (run_icegl_layer.cell36_order); r2 = r1 -> layer
    with the members of each same-formula group of the top 25 unscored with probability 1 - p(rank) (rank in r1);
  * P-S1 queries: r0 = base; r3 = base -> layer with the same coverage draw;
  * models M0 (full coverage, reproduces Enmienda 18), M1 (p = 0.65, rank 1 always scored), M2 (p by rank as in the
    0.520: 1 / 0.35 / 0.54 / 0.77); 20 draws per model (seeds 0-19), RR per query = mean over draws;
  * IC95 by paired bootstrap over molecules (bench.paired_delta); P mix = 0.16 S1 + 0.84 S2 with a joint bootstrap
    over P molecules (truth_key).
Bases A (cache/base.npy) and B (cache/base_full_nolib.npy); IR2L out-of-fold scores, seeds (0,1), (4,5), (6,7).
Reading fixed in PROTOCOL.txt (Enmienda 20) before running.
Params (CASMI_PARAMS): draws (20), out_name (coverage_layer), shards (p,f1a,f1b,f2a,f2b).
Outputs: results/<out_name>/deltas.csv, mix.csv, summary.json; run metrics.json.
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'submissions' / 'isolayer_0520'))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / str(PARAMS.get('out_name', 'coverage_layer'))
OUT.mkdir(parents=True, exist_ok=True)
os.environ['CASMI_PARAMS'] = json.dumps({'shards': PARAMS.get('shards', 'p,f1a,f1b,f2a,f2b'), 'out_name': 'icegl_layer'})
import bench as B  # noqa: E402
from run_iso_layer import positions  # noqa: E402
import isolayer as IL  # noqa: E402
import run_icegl_layer as R  # noqa: E402  (cell36_order, load_icegl, build_lists, rr_first)

DRAWS = int(PARAMS.get('draws', 20))
TOPN = 25
BASES = {'A': 'base.npy', 'B': 'base_full_nolib.npy'}
SEEDS = {'s01': 'libir_scores.parquet', 's45': 'libir_scores_s45.parquet', 's67': 'libir_scores_s67.parquet'}
MODELS = ('M0', 'M1', 'M2')
RANK_P = ((1, 1, 1.0), (2, 5, 0.35), (6, 10, 0.54), (11, 25, 0.77))
W_S1 = 0.16


def p_slot(model, slot):
    r = slot + 1
    if model == 'M0' or r == 1:
        return 1.0
    if model == 'M1':
        return 0.65
    for a, b, p in RANK_P:
        if a <= r <= b:
            return p
    return 1.0


def coverage_mask(formulas, model, rng):
    """Boolean array: True = member of a same-formula group of the top 25 left without a score in this draw."""
    n = min(len(formulas), TOPN)
    out = np.zeros(len(formulas), bool)
    if model == 'M0':
        return out
    cnt = Counter(formulas[:n])
    u = rng.random(n)
    for s in range(n):
        if cnt[formulas[s]] >= 2 and u[s] >= p_slot(model, s):
            out[s] = True
    return out


def layer_rr(f, t, ir, lm, unscored):
    ir = np.where(unscored, np.nan, ir.astype(np.float64))
    lm = np.where(unscored, np.nan, lm.astype(np.float64))
    o, rep = IL.layer_one(list(f), ir, lm)
    return R.rr_first(t[np.asarray(o)]), rep


def run_queries(Q, lists, ir_key, after_cell36):
    """Per query: base RR and mean layer RR per model; counters of members scored/unscored."""
    base_rr, lay = {}, {m: {} for m in MODELS}
    cnt = {m: dict(members=0, unscored=0, truth_unscored=0, truth_in_group=0) for m in MODELS}
    for qid in Q:
        L = lists[qid]
        f, t, lm, ir = L['formula'], L['truth'], L['lm'], L[ir_key]
        if after_cell36:
            o1 = np.asarray(R.cell36_order(f, L['ice'], L['gl']))
            f, t, lm, ir = f[o1], t[o1], lm[o1], ir[o1]
        base_rr[qid] = R.rr_first(t)
        n = min(len(f), TOPN)
        fc = Counter(f[:n])
        ingroup = np.array([fc[f[s]] >= 2 for s in range(n)] + [False] * (len(f) - n))
        for m in MODELS:
            rng = np.random.default_rng([int(qid), MODELS.index(m)])
            vals = []
            for d in range(DRAWS if m != 'M0' else 1):
                un = coverage_mask(f, m, rng)
                rr, _ = layer_rr(f, t, ir, lm, un)
                vals.append(rr)
                cnt[m]['members'] += int(ingroup.sum())
                cnt[m]['unscored'] += int(un.sum())
                cnt[m]['truth_in_group'] += int((t & ingroup).any())
                cnt[m]['truth_unscored'] += int((t & un).any())
            lay[m][qid] = float(np.mean(vals))
    return pd.Series(base_rr), {m: pd.Series(v) for m, v in lay.items()}, cnt


def joint_mix(q, d1, d2, n_boot=2000, seed=0):
    """0.16 mean(dS1) + 0.84 mean(dS2) over P molecules, bootstrap resampling molecules (truth_key)."""
    rng = np.random.default_rng(seed)
    qp = q[q.panel == 'P'].set_index('qid')
    s1 = pd.Series(d1).rename('d1').to_frame().join(qp.truth_key)
    s2 = pd.Series(d2).rename('d2').to_frame().join(qp.truth_key)
    mols = sorted(set(s1.truth_key) | set(s2.truth_key))
    a1 = s1.groupby('truth_key').d1.mean().reindex(mols)
    a2 = s2.groupby('truth_key').d2.mean().reindex(mols)
    point = W_S1 * a1.mean() + (1 - W_S1) * a2.mean()
    v1, v2 = a1.to_numpy(), a2.to_numpy()
    idx = rng.integers(0, len(mols), (n_boot, len(mols)))
    bs = W_S1 * np.nanmean(v1[idx], 1) + (1 - W_S1) * np.nanmean(v2[idx], 1)
    return dict(mix=float(point), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                s1=float(a1.mean()), s2=float(a2.mean()), n_mol_s1=int(a1.notna().sum()), n_mol_s2=int(a2.notna().sum()))


def main():
    t0 = time.time()
    q, c, feats = B.load()
    qid = c.qid.values
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    ig, dup = R.load_icegl()
    m = c[['qid', 'pid']].merge(ig[['qid', 'pid', 'ice', 'gl']], on=['qid', 'pid'], how='left')
    c = c.assign(ice=m.ice.values, gl=m.gl.values, lm=c.lib_max.values.astype(np.float64))
    scored_rows = np.isfinite(c.ice.values) | np.isfinite(c.gl.values)
    for s, f in SEEDS.items():
        irs = pd.read_parquet(HERE / 'results' / 'iso_layer' / f, columns=['qid', 'pid', 'IR2L'])
        mm = c[['qid', 'pid']].merge(irs, on=['qid', 'pid'], how='left')
        c[f'ir_{s}'] = np.where(grp, mm.IR2L.values, np.nan)
    qinfo = q.set_index('qid')
    sq = pd.Series(scored_rows).groupby(qid).any()
    Qs = [k for k in sq.index[sq.values] if qinfo.scenario.get(k) == 'S2']
    qs = q[q.qid.isin(set(Qs))].copy()
    p_s1 = q[(q.panel == 'P') & (q.scenario == 'S1')].qid.tolist()
    q1 = q[q.qid.isin(set(p_s1))].copy()
    print(f'S2 queries with ICE+GL {len(Qs)}, P-S1 queries {len(p_s1)}, draws {DRAWS}', flush=True)
    cols = ['is_truth', 'formula', 'ice', 'gl', 'lm'] + [f'ir_{s}' for s in SEEDS]
    rows, mix_rows, counters = [], [], {}
    for bname, bf in BASES.items():
        bs = np.load(Path(B.CACHE) / bf)
        pos = positions(qid, bs)
        lists2 = R.build_lists(c, set(Qs), pos, cols)
        lists1 = R.build_lists(c.assign(ice=np.nan, gl=np.nan), set(p_s1), pos, cols)
        for s in SEEDS:
            b2, l2, c2 = run_queries(Qs, lists2, f'ir_{s}', True)
            Q1 = [k for k in p_s1 if k in lists1]
            b1, l1, c1 = run_queries(Q1, lists1, f'ir_{s}', False)
            b1, l1 = b1.reindex(p_s1).fillna(0.0), {k: v.reindex(p_s1).fillna(0.0) for k, v in l1.items()}
            counters[f'{bname}_{s}'] = dict(S2=c2, PS1=c1)
            for mdl in MODELS:
                for qsub, base_rr, lay_rr, part in ((qs, b2, l2[mdl], 'S2_after_cell36'), (q1, b1, l1[mdl], 'PS1_bare')):
                    d = B.paired_delta(qsub, base_rr, lay_rr)
                    for r in d.to_dict('records'):
                        r.update(base=bname, seeds=s, model=mdl, part=part, ps=r['panel'] + r['scenario'])
                        rows.append(r)
                dp2 = (l2[mdl] - b2)
                dp2 = dp2[dp2.index.isin(set(qs.qid[qs.panel == 'P']))]
                jm = joint_mix(q, (l1[mdl] - b1).to_dict(), dp2.to_dict())
                jm.update(base=bname, seeds=s, model=mdl)
                mix_rows.append(jm)
            print(f'[{bname} {s}] done ({time.time() - t0:.0f}s)', flush=True)
    res = pd.DataFrame(rows)
    keep = ['base', 'seeds', 'model', 'part', 'ps', 'n', 'mrr_a', 'mrr_b', 'delta', 'lo', 'hi', 'rescues', 'losses']
    res = res[keep]
    res.to_csv(OUT / 'deltas.csv', index=False)
    mix = pd.DataFrame(mix_rows)
    mix.to_csv(OUT / 'mix.csv', index=False)
    show = res[res.ps.isin(['PS2', 'F1S2', 'F2S2', 'PS1'])]
    for (bname, s), g in show.groupby(['base', 'seeds'], sort=False):
        print(f'\n[{bname} {s}]', flush=True)
        for r in g.to_dict('records'):
            print(f"  {r['model']} {r['ps']:<5} n {r['n']:>4}  {r['mrr_a']:.4f}->{r['mrr_b']:.4f} "
                  f"{r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]", flush=True)
    print('\nP mix (0.16 S1 + 0.84 S2 after cell 36), joint bootstrap over molecules:', flush=True)
    for r in mix.to_dict('records'):
        print(f"  [{r['base']} {r['seeds']} {r['model']}] mix {r['mix']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]  "
              f"S1 {r['s1']:+.4f}  S2 {r['s2']:+.4f}", flush=True)
    # reading fixed in Enmienda 20 (M2, seeds 0,1, base A)
    mA = mix[(mix.base == 'A') & (mix.seeds == 's01') & (mix.model == 'M2')].iloc[0]
    fA = res[(res.base == 'A') & (res.seeds == 's01') & (res.model == 'M2') & (res.ps == 'F1S2')].iloc[0]
    harm = bool(mA['mix'] < -0.002 or fA['hi'] < 0)
    reading = dict(M2_A_s01_mix=float(mA['mix']), M2_A_s01_mix_ci=[float(mA['lo']), float(mA['hi'])],
                   M2_A_s01_F1S2=float(fA['delta']), M2_A_s01_F1S2_ci=[float(fA['lo']), float(fA['hi'])],
                   harm=harm, recommendation='no enviar tal cual' if harm else 'sin daño por cobertura parcial')
    m0 = res[(res.model == 'M0') & (res.part == 'S2_after_cell36') & (res.seeds == 's01')]
    meta = dict(draws=DRAWS, rank_p=RANK_P, s2_queries=len(Qs), ps1_queries=len(p_s1), reading=reading,
                m0_reproduces_e18={f"{r['base']}_{r['ps']}": round(r['delta'], 4) for r in m0.to_dict('records')
                                   if r['ps'] in ('PS2', 'F1S2', 'F2S2')},
                counters=counters, seconds=round(time.time() - t0, 1))
    (OUT / 'summary.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    (RUN_DIR / 'metrics.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    print('\nREADING (Enmienda 20):', json.dumps(reading, indent=1), flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

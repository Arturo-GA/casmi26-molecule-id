"""Does the protected isomer layer still help AFTER the 0.520's ICE+GL fusion? (sigbench_20261202, Enmienda 18)

In the private variant submissions/isolayer_0520 the layer runs after the 0.520's last cell (ICE+GL, cell 36), on the
order that cell leaves. This script simulates that order on the S2 queries scored by the ICE+GL kernels
(data/icegl/<shard>/icegl_scores.parquet: ICE and GLACIER scores of the top-20 ISO candidates of every query):
  r0  base (A = cache/base.npy, Engine 1 with library features; B = cache/base_full_nolib.npy)
  r1  base -> cell 36: gl_fuse.rerank_multi on the top 25 (same-formula groups, z(1/rank) + 0.5 z(ice) + 0.5 z(gl),
      min_covered 2, 1e-9 tie grid when both re-scorers contribute, slot-preserving; unscored member -> z 0).
      cell36_order() below re-implements it; it is checked against the original gl_fuse.py when that file exists.
  r2  r1 -> layer: isolayer.layer_one from submissions/isolayer_0520 (the deployed function; protected library leader,
      z(1/new rank) + 2 z(IR2L)), IR2L = out-of-fold scores of run_iso_libir.py (seeds 0,1) and of
      run_iso_libir_seeds.py (4,5) and (6,7)
  r3  base -> layer without ICE+GL (the Enmienda 16/17 layer on the same queries)
  r4  r3 -> cell 36 (reverse order; descriptive only)
Rule (fixed in PROTOCOL.txt, Enmienda 18, before the ICE+GL data were read): see rule() below.
Params (CASMI_PARAMS): shards (default p,f1a,f1b,f2a,f2b), icegl_dir, out_name (default icegl_layer), gl_fuse (path of
the original gl_fuse.py for the parity check).
Outputs: results/<out_name>/deltas.csv, coverage.csv, rule.json, rr.parquet; run metrics.json.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'submissions' / 'isolayer_0520'))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
import bench as B  # noqa: E402
from run_iso_layer import positions  # noqa: E402
import isolayer as IL  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / str(PARAMS.get('out_name', 'icegl_layer'))
OUT.mkdir(parents=True, exist_ok=True)
SHARDS = str(PARAMS.get('shards', 'p,f1a,f1b,f2a,f2b')).split(',')
ICEGL_DIR = Path(PARAMS.get('icegl_dir', HERE / 'data' / 'icegl'))
GL_FUSE = PARAMS.get('gl_fuse', r'C:\Users\Arturo\AppData\Local\Temp\claude\d068206c0d35b7fd'
                                r'\d8bcee22-560b-47fc-9a76-1eacebc5f0d1\scratchpad\icegl_src\casmi26-glacier\gl_fuse.py')
TOPN = 25
BASES = {'A': 'base.npy', 'B': 'base_full_nolib.npy'}
SEEDS = {'s01': 'libir_scores.parquet', 's45': 'libir_scores_s45.parquet', 's67': 'libir_scores_s67.parquet'}
PANELS = ('PS2', 'F1S2', 'F2S2')


# --------------------------------------------------------------------------------- cell 36 (re-implementation) ---
def _clean(v):
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def _z_gl(vals):
    """gl_fuse._z: (x - mean) / std(ddof 1) over non-missing; missing / std 0 / n < 2 -> 0."""
    ok = [v is not None and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if not sd > 0:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def cell36_order(formulas, ice, gl, lams=(0.5, 0.5), top_n=TOPN, min_covered=2, tie_eps=1e-9):
    """gl_fuse.rerank_multi(smis, None, [1/(i+1)], formulas, [ice, gl], [0.5, 0.5], top_n=25) with list re-scorers."""
    n = len(formulas)
    order = list(range(n))
    scores = [1.0 / (i + 1) for i in range(n)]
    groups = {}
    for i in range(min(top_n, n)):
        groups.setdefault(formulas[i], []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = []
        for sc, lam in zip((ice, gl), lams):
            v = [_clean(sc[i]) for i in idx]
            cols.append((v, lam, sum(x is not None for x in v)))
        if not any(c >= max(2, min_covered) for _, _, c in cols):
            continue
        fused = _z_gl([scores[i] for i in idx])
        n_act = 0
        for v, lam, c in cols:
            if c >= 2:
                fused = [a + lam * b for a, b in zip(fused, _z_gl(v))]
                n_act += 1
        if n_act >= 2 and tie_eps > 0:
            fused = [round(x / tie_eps) for x in fused]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


def load_gl_fuse():
    p = Path(GL_FUSE)
    if not p.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location('gl_fuse_original', str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------------ data ---
def load_icegl():
    parts = []
    for sh in SHARDS:
        f = ICEGL_DIR / sh / 'icegl_scores.parquet'
        if not f.exists():
            raise FileNotFoundError(f'missing shard {sh}: {f}')
        parts.append(pd.read_parquet(f, columns=['qid', 'pid', 'ice', 'gl']).assign(shard=sh))
    ig = pd.concat(parts, ignore_index=True)
    dup = int(ig.duplicated(['qid', 'pid']).sum())
    return ig.drop_duplicates(['qid', 'pid']), dup


def rr_first(truth_list):
    t = np.flatnonzero(truth_list[:TOPN])
    return 1.0 / (t[0] + 1) if len(t) else 0.0


def simulate(Q, lists, ir_key, gfo=None):
    """Per query RR for r0..r4 and a few counters. lists[qid] = dict of top-25 arrays in base order."""
    out, parity_bad, parity_n = {}, 0, 0
    cnt = dict(cell36_moved_q=0, layer_after_moved_q=0, layer_bare_moved_q=0)
    for qid in Q:
        L = lists[qid]
        f, t, ice, gl, lm = L['formula'], L['truth'], L['ice'], L['gl'], L['lm']
        ir = L[ir_key]
        o1 = cell36_order(f, ice, gl)
        if gfo is not None:
            ref = gfo.rerank_multi([str(i) for i in range(len(f))], None, [1.0 / (i + 1) for i in range(len(f))], list(f),
                                   [[_clean(x) for x in ice], [_clean(x) for x in gl]], [0.5, 0.5], top_n=TOPN)
            parity_n += 1
            parity_bad += int(list(ref) != list(o1))
        o1 = np.asarray(o1)
        f1, t1, lm1, ir1 = f[o1], t[o1], lm[o1], ir[o1]
        o2, _ = IL.layer_one(list(f1), ir1, lm1)
        o2 = np.asarray(o2)
        o3, _ = IL.layer_one(list(f), ir, lm)
        o3 = np.asarray(o3)
        f3, t3, ice3, gl3 = f[o3], t[o3], ice[o3], gl[o3]
        o4 = np.asarray(cell36_order(f3, ice3, gl3))
        out[qid] = dict(r0=rr_first(t), r1=rr_first(t1), r2=rr_first(t1[o2]), r3=rr_first(t3), r4=rr_first(t3[o4]))
        cnt['cell36_moved_q'] += int((o1 != np.arange(len(o1))).any())
        cnt['layer_after_moved_q'] += int((o2 != np.arange(len(o2))).any())
        cnt['layer_bare_moved_q'] += int((o3 != np.arange(len(o3))).any())
    rr = pd.DataFrame.from_dict(out, orient='index')
    rr.index.name = 'qid'
    return rr, cnt, (parity_n, parity_bad)


def build_lists(c, qset, pos, cols):
    m = c.qid.isin(qset).values & (pos <= TOPN)
    d = c.loc[m, ['qid'] + cols].assign(pos=pos[m]).sort_values(['qid', 'pos'], kind='mergesort')
    lists = {}
    for qid, g in d.groupby('qid', sort=False):
        lists[qid] = {k: g[k].to_numpy() for k in cols}
        lists[qid]['truth'] = g['is_truth'].to_numpy(bool)
        lists[qid]['formula'] = g['formula'].to_numpy(object)
    return lists


def rule(D):
    """D[(seeds, base, panel)] = row of the r2 - r1 comparison (all scored queries)."""
    a_vals = {f'{b}_{p}': D[('s01', b, p)]['delta'] for b in 'AB' for p in ('PS2', 'F1S2')}
    a = all(v >= -0.002 for v in a_vals.values())
    b_panels = [p for p in ('PS2', 'F1S2') if D[('s01', 'B', p)]['delta'] > 0 and D[('s01', 'B', p)]['lo'] > 0]
    c_hold = [p for p in b_panels if all(D[(s, 'B', p)]['delta'] > 0 for s in ('s45', 's67'))]
    c_floor = {f'{s}_{b}_{p}': D[(s, b, p)]['delta'] for s in ('s45', 's67') for b in 'AB' for p in ('PS2', 'F1S2')}
    c = bool(c_hold) and all(v >= -0.004 for v in c_floor.values())
    return dict(a=a, a_values=a_vals, b=bool(b_panels), b_panels=b_panels, c=c, c_panels_holding=c_hold,
                c_floor_values=c_floor, keep_layer=bool(a and b_panels and c),
                reading='(c) holds if at least one panel that met (b) stays > 0 with both other seed pairs')


def main():
    t0 = time.time()
    q, c, feats = B.load()
    qid = c.qid.values
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    ig, dup = load_icegl()
    m = c[['qid', 'pid']].merge(ig[['qid', 'pid', 'ice', 'gl']], on=['qid', 'pid'], how='left')
    assert len(m) == len(c)
    c = c.assign(ice=m.ice.values, gl=m.gl.values, lm=c.lib_max.values.astype(np.float64))
    scored_rows = np.isfinite(c.ice.values) | np.isfinite(c.gl.values)
    print(f'ICE+GL rows {len(ig)} (dup dropped {dup}); matched to bench rows {int(scored_rows.sum())}; '
          f'outside truth-formula group {int((scored_rows & ~grp).sum())}', flush=True)
    for s, f in SEEDS.items():
        irs = pd.read_parquet(HERE / 'results' / 'iso_layer' / f, columns=['qid', 'pid', 'IR2L'])
        mm = c[['qid', 'pid']].merge(irs, on=['qid', 'pid'], how='left')
        c[f'ir_{s}'] = np.where(grp, mm.IR2L.values, np.nan)
    qinfo = q.set_index('qid')
    sq = pd.Series(scored_rows).groupby(qid).any()
    Qs = [k for k in sq.index[sq.values] if qinfo.scenario.get(k) == 'S2']
    qs = q[q.qid.isin(set(Qs))].copy()
    qs['ps'] = qs.panel + qs.scenario
    print('scored S2 queries by panel:', qs.ps.value_counts().to_dict(), flush=True)
    # truth scored by both re-scorers (sensitivity subset)
    tr = c[c.is_truth & c.qid.isin(set(Qs))]
    t_both = set(tr.loc[np.isfinite(tr.ice.values) & np.isfinite(tr.gl.values), 'qid'])
    gfo = load_gl_fuse()
    print('original gl_fuse for the parity check:', 'found' if gfo is not None else 'NOT found (re-implementation only)',
          flush=True)
    cols = ['is_truth', 'formula', 'ice', 'gl', 'lm'] + [f'ir_{s}' for s in SEEDS]
    rows, cov_rows, rr_all, counters, parity = [], [], [], {}, {}
    D = {}
    for bname, bf in BASES.items():
        bs = np.load(Path(B.CACHE) / bf)
        assert len(bs) == len(c)
        pos = positions(qid, bs)
        lists = build_lists(c, set(Qs), pos, cols)
        missing = [k for k in Qs if k not in lists]
        assert not missing, f'{len(missing)} scored queries without a top-25 list'
        # coverage of the truth-formula group inside the top 25
        g25 = grp & (pos <= TOPN) & c.qid.isin(set(Qs)).values
        cg = pd.DataFrame({'qid': qid[g25], 'ice': np.isfinite(c.ice.values[g25]), 'gl': np.isfinite(c.gl.values[g25]),
                           'truth': c.is_truth.values[g25]})
        per_q = cg.groupby('qid').agg(n=('ice', 'size'), ice=('ice', 'sum'), gl=('gl', 'sum'))
        per_q['ps'] = qs.set_index('qid').ps.reindex(per_q.index).values
        tin = cg[cg.truth].groupby('qid').size()
        for ps, g in per_q.groupby('ps'):
            nq = int((qs.ps == ps).sum())
            cov_rows.append(dict(base=bname, panel=ps, queries=nq, with_group_in_top25=int((g.n >= 2).sum()),
                                 group_size_mean=round(float(g.n.mean()), 2),
                                 ice_cov=round(float(g.ice.sum() / g.n.sum()), 3), gl_cov=round(float(g.gl.sum() / g.n.sum()), 3),
                                 c36_eligible=int(((g.n >= 2) & ((g.ice >= 2) | (g.gl >= 2))).sum()),
                                 truth_in_top25=int(tin.reindex(g.index).notna().sum()),
                                 truth_scored_both=int(len(set(g.index) & t_both))))
        for s in SEEDS:
            rr, cnt, par = simulate(Qs, lists, f'ir_{s}', gfo if s == 's01' else None)
            counters[f'{bname}_{s}'] = cnt
            if par[0]:
                parity[bname] = dict(queries=par[0], mismatches=par[1])
                assert par[1] == 0, f'cell36_order differs from gl_fuse.rerank_multi on {par[1]} queries'
            rr_all.append(rr.assign(base=bname, seeds=s).reset_index())
            comps = {'layer_after (r2-r1)': ('r1', 'r2'), 'layer_bare (r3-r0)': ('r0', 'r3'),
                     'icegl (r1-r0)': ('r0', 'r1'), 'icegl_then_layer (r2-r0)': ('r0', 'r2'),
                     'layer_then_icegl (r4-r0)': ('r0', 'r4'), 'order (r2-r4)': ('r4', 'r2')}
            for subset, qsub in [('all', qs), ('truth_scored_both', qs[qs.qid.isin(t_both)])]:
                for cname, (ka, kb) in comps.items():
                    if s != 's01' and not cname.startswith('layer_'):
                        continue
                    d = B.paired_delta(qsub, rr[ka], rr[kb])
                    d['ps'] = d.panel + d.scenario
                    for r in d.to_dict('records'):
                        r.update(base=bname, seeds=s, comparison=cname, subset=subset)
                        rows.append(r)
                        if subset == 'all' and cname == 'layer_after (r2-r1)':
                            D[(s, bname, r['ps'])] = r
    res = pd.DataFrame(rows)
    keep = ['base', 'seeds', 'comparison', 'subset', 'ps', 'n', 'mrr_a', 'mrr_b', 'delta', 'lo', 'hi', 'rescues', 'losses',
            'top1_gain', 'top1_loss']
    res = res[keep]
    res.to_csv(OUT / 'deltas.csv', index=False)
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(OUT / 'coverage.csv', index=False)
    pd.concat(rr_all, ignore_index=True).to_parquet(OUT / 'rr.parquet', index=False)
    print('\ncoverage (truth-formula group inside the top 25):\n', cov.to_string(index=False), flush=True)
    show = res[(res.subset == 'all') & res.ps.isin(PANELS + ('ALL',))]
    for (bname, s), g in show.groupby(['base', 'seeds'], sort=False):
        print(f'\n[{bname} {s}]', flush=True)
        for r in g.to_dict('records'):
            print(f"  {r['comparison']:<26} {r['ps']:<5} n {r['n']:>4}  {r['mrr_a']:.4f}->{r['mrr_b']:.4f} "
                  f"{r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] {r['rescues']}/{r['losses']}", flush=True)
    sens = res[(res.subset == 'truth_scored_both') & (res.seeds == 's01') & res.comparison.str.startswith('layer_after')
               & res.ps.isin(PANELS)]
    print('\nsensitivity, truth scored by ICE and GL (r2-r1, seeds 0,1):', flush=True)
    for r in sens.to_dict('records'):
        print(f"  [{r['base']}] {r['ps']:<5} n {r['n']:>4} {r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]", flush=True)
    # approximate class mix for P: S1 has no ICE/GL scores -> bare-layer S1 delta of all P-S1 queries
    approx = {}
    try:
        p_s1 = q[(q.panel == 'P') & (q.scenario == 'S1')].qid.tolist()
        for bname, bf in BASES.items():
            bs = np.load(Path(B.CACHE) / bf)
            pos = positions(qid, bs)
            lists1 = build_lists(c.assign(ice=np.nan, gl=np.nan), set(p_s1), pos, cols)
            rr1, _, _ = simulate([k for k in p_s1 if k in lists1], lists1, 'ir_s01')
            rr1 = rr1.reindex(p_s1).fillna(0.0)
            ds1 = float((rr1.r3 - rr1.r0).mean())
            ds2 = D[('s01', bname, 'PS2')]['delta']
            approx[bname] = dict(P_S1_bare=round(ds1, 4), P_S2_after=round(ds2, 4), mix=round(0.16 * ds1 + 0.84 * ds2, 4))
        print('\napprox P mix (0.16 * bare S1 + 0.84 * S2 after ICE+GL):', approx, flush=True)
    except Exception as e:  # descriptive only
        print('approx mix failed:', type(e).__name__, e, flush=True)
    rj = None
    if all((s, b, p) in D for s in SEEDS for b in 'AB' for p in ('PS2', 'F1S2')):
        rj = rule(D)
        print('\nRULE (Enmienda 18):', json.dumps(rj, indent=1), flush=True)
    else:
        print('\nRULE not evaluated: some panel is missing (smoke or partial shards)', flush=True)
    meta = dict(shards=SHARDS, scored_queries=len(Qs), by_panel=qs.ps.value_counts().to_dict(), parity=parity,
                counters=counters, rule=rj, approx_mix=approx, seconds=round(time.time() - t0, 1))
    (OUT / 'rule.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    (RUN_DIR / 'metrics.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

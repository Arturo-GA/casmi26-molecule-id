"""ICE-TIMS: score the pod outputs locally (labels never left this PC).

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\ice_tims_20261123\\score.py
Reads results/out/<job>/ice_scores.parquet (ICE score of every candidate of every list) and replays the author's
fusion 1/(3 + r_list) + w/(3 + r_ice) for several N, w and both modes. Writes results/score.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / 'results'
R10 = ROOT / 'experiments' / 'r10_r8_confirmation_0479_gpu'
NS = [5, 10, 15, 20, 25]
WS = [0.25, 0.5, 1.0, 2.0]
RNG = np.random.default_rng(20261123)


def rerank(ice, n, w, mode):
    """Positions of the list after the author's fusion (same arithmetic as ice_rerank.py)."""
    L = len(ice)
    n = min(n, L)
    v = ice[:n]
    fin = np.flatnonzero(np.isfinite(v))
    if len(fin) < 2:
        return np.arange(L)
    ir = np.full(n, n + 1.0)
    ir[fin[np.argsort(-v[fin], kind='stable')]] = np.arange(1, len(fin) + 1)
    sc = 1.0 / (3.0 + np.arange(1, n + 1)) + w / (3.0 + ir)
    start = 1 if mode == 'safe' else 0
    order = list(range(start)) + [start + int(i) for i in np.argsort(-sc[start:], kind='stable')]
    return np.array(order + list(range(n, L)))


def load(job_names):
    """ice_scores of one or two checkpoints -> frame (mol, rank, smiles, ice); two checkpoints = mean of ranks."""
    frames = []
    for j in job_names:
        p = RES / 'out' / j / 'ice_scores.parquet'
        if not p.exists():
            return None
        d = pd.read_parquet(p)
        col = [c for c in d.columns if c.startswith('ice_')][0]
        frames.append(d[['mol', 'rank', 'smiles', col]].rename(columns={col: 'ice'}))
    if len(frames) == 1:
        return frames[0]
    a, b = frames
    m = a.merge(b, on=['mol', 'rank', 'smiles'], suffixes=('_a', '_b'))
    ra = m.groupby('mol').ice_a.rank()
    rb = m.groupby('mol').ice_b.rank()
    m['ice'] = (ra + rb) / 2          # NaN in either checkpoint stays NaN, as in the author's code
    return m[['mol', 'rank', 'smiles', 'ice']]


def lists_of(d):
    out = {}
    for mol, g in d.sort_values(['mol', 'rank']).groupby('mol', sort=True):
        out[mol] = (g.ice.to_numpy(float), g.smiles.tolist())
    return out


def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan')] * 2
    b = RNG.choice(x, size=(2000, len(x)), replace=True).mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def evaluate(L, truth_pos, groups=None):
    """L: mol -> (ice, smiles); truth_pos: mol -> position of the answer in the list or None."""
    mols = sorted(L)
    base = np.array([0.0 if truth_pos.get(m) is None else 1.0 / (truth_pos[m] + 1) for m in mols])
    rows = []
    for mode in ('safe', 'free'):
        for n in NS:
            for w in WS:
                new, lead, lead_good, lead_bad = [], 0, 0, 0
                for m in mols:
                    ice, _ = L[m]
                    o = rerank(ice, n, w, mode)
                    tp = truth_pos.get(m)
                    if o[0] != 0:
                        lead += 1
                        lead_good += tp is not None and o[0] == tp
                        lead_bad += tp == 0
                    new.append(0.0 if tp is None else 1.0 / (int(np.flatnonzero(o == tp)[0]) + 1))
                new = np.array(new)
                dl = new - base
                r = dict(mode=mode, n=n, w=w, base=float(base.mean()), mrr=float(new.mean()), delta=float(dl.mean()), ci=ci(dl),
                         up=int((dl > 1e-9).sum()), down=int((dl < -1e-9).sum()), leaders_changed=lead,
                         leader_gained=int(lead_good), leader_lost=int(lead_bad),
                         top1_base=int((base == 1).sum()), top1=int((new == 1).sum()))
                if groups:
                    for gname, gset in groups.items():
                        idx = np.array([m in gset for m in mols])
                        r[f'delta_{gname}'] = float(dl[idx].mean()) if idx.any() else float('nan')
                        r[f'ci_{gname}'] = ci(dl[idx])
                rows.append(r)
    return rows, base, mols


def standalone(L, truth_pos):
    """ICE alone among the candidates of the list: where does it put the answer (only lists that contain it)."""
    r = []
    for m, (ice, _) in L.items():
        tp = truth_pos.get(m)
        if tp is None or not np.isfinite(ice[tp]):
            continue
        v = np.where(np.isfinite(ice), ice, -np.inf)
        r.append(1 + int((v > v[tp]).sum()))
    r = np.array(r)
    return dict(n=int(len(r)), top1=float((r == 1).mean()), top3=float((r <= 3).mean()), mrr=float((1 / r).mean()), median_rank=float(np.median(r)))


def show(title, rows, keys=('delta',)):
    print(f'\n== {title}')
    for r in rows:
        extra = ' | '.join(f"{k} {r[k]:+.4f} [{r['ci_' + k.split('delta_')[-1]][0]:+.4f},{r['ci_' + k.split('delta_')[-1]][1]:+.4f}]" for k in keys if k != 'delta')
        print(f"  {r['mode']:4s} N {r['n']:2d} w {r['w']:<4} | {r['base']:.4f} -> {r['mrr']:.4f} ({r['delta']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]) "
              f"up/down {r['up']}/{r['down']} | leaders {r['leaders_changed']} (+{r['leader_gained']}/-{r['leader_lost']}) top1 {r['top1_base']}->{r['top1']}"
              + (f' | {extra}' if extra else ''))


def main():
    out = {}
    # ---------------- A: R10 real lists (clean, Orbitrap, unknown collision energy)
    keys = json.load(open(R10 / 'post_run_candidate_keys.json'))
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    for tag, jobs in (('ft3', ['a_n25_ft3']), ('ft2', ['a_n25_ft2']), ('ft3+ft2', ['a_n25_ft3', 'a_n25_ft2'])):
        d = load(jobs)
        if d is None:
            continue
        L = lists_of(d)
        missing = sum(s not in keys for _, (_, sm) in L.items() for s in sm)
        tp = {}
        for m, (_, sm) in L.items():
            k = labels[m]['key']
            pos = [i for i, s in enumerate(sm) if keys.get(s) == k]
            tp[m] = pos[0] if pos else None
        groups = dict(cal={m for m in L if labels[m]['split'] != 'confirmation'}, conf={m for m in L if labels[m]['split'] == 'confirmation'})
        rows, base, mols = evaluate(L, tp, groups)
        cov = float(np.mean([np.isfinite(v[0]).mean() for v in L.values()]))
        print(f"\n#### A (R10) {tag}: molecules {len(L)}, answer in list {sum(v is not None for v in tp.values())}, candidate keys missing {missing}, ICE coverage {cov:.3f}")
        print('   ICE alone:', standalone(L, tp))
        best = {mode: max((r for r in rows if r['mode'] == mode), key=lambda r: r['delta_cal']) for mode in ('safe', 'free')}
        show(f'A {tag}: chosen on calibration, read on confirmation', list(best.values()), keys=('delta', 'delta_cal', 'delta_conf'))
        show(f'A {tag}: all settings', rows, keys=('delta', 'delta_conf'))
        out[f'A_{tag}'] = dict(rows=rows, standalone=standalone(L, tp), chosen=best, coverage=cov)
    # the pipeline's own (not fine-tuned) ICEBERG on the same candidates, as a reference
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet', columns=['molecule_id', 'metric_key', 'ice', 'gl', 'neural_score'])
    ref = {}
    for col in ('ice', 'gl', 'neural_score'):
        r = []
        for m, g in ev.groupby('molecule_id'):
            t = g[g.metric_key == labels[m]['key']]
            if len(t) == 0 or not np.isfinite(t[col].iloc[0]):
                continue
            v = g[col].fillna(-np.inf).to_numpy()
            r.append(1 + int((v > t[col].iloc[0]).sum()))
        r = np.array(r)
        ref[col] = dict(n=int(len(r)), top1=float((r == 1).mean()), mrr=float((1 / r).mean()))
    print('\n   pipeline scorers alone on R10 (same 25 candidates):', ref)
    out['A_reference'] = ref
    # ---------------- B: natural-product examples, timsTOF (contaminated: optimistic bound)
    priv = HERE / 'private' / 'B_lists.parquet'
    if priv.exists():
        bl = pd.read_parquet(priv)
        tpb = bl[bl.is_true].set_index('molecule_id').pos.to_dict()
        for tag, jobs in (('ft3', ['b_n25_ft3']), ('ft2', ['b_n25_ft2']), ('ft3+ft2', ['b_n25_ft3', 'b_n25_ft2'])):
            d = load(jobs)
            if d is None:
                continue
            L = lists_of(d)
            tp = {m: (int(tpb[m]) if m in tpb else None) for m in L}
            rows, base, mols = evaluate(L, tp)
            print(f"\n#### B (NP examples, timsTOF, CONTAMINATED) {tag}: molecules {len(L)}, answer in list {sum(v is not None for v in tp.values())}")
            print('   ICE alone:', standalone(L, tp))
            show(f'B {tag}', rows)
            out[f'B_{tag}'] = dict(rows=rows, standalone=standalone(L, tp))
    # ---------------- C: visible test (no labels): how much would it move
    for tag, jobs in (('n10_ft3', ['c_n10_ft3']), ('ft3', ['c_n25_ft3']), ('ft2', ['c_n25_ft2']), ('ft3+ft2', ['c_n25_ft3', 'c_n25_ft2'])):
        d = load(jobs)
        if d is None:
            continue
        L = lists_of(d)
        print(f"\n#### C (visible test, no labels) {tag}: molecules {len(L)}, ICE coverage {np.mean([np.isfinite(v[0]).mean() for v in L.values()]):.3f}")
        rows = []
        for mode in ('safe', 'free'):
            for n in NS:
                if n > max(len(v[0]) for v in L.values()):
                    continue
                for w in WS:
                    ch = sum((rerank(v[0], n, w, mode) != np.arange(len(v[0]))).any() for v in L.values())
                    ld = sum(rerank(v[0], n, w, mode)[0] != 0 for v in L.values())
                    rows.append(dict(mode=mode, n=n, w=w, lists_changed=int(ch), leaders_changed=int(ld)))
        for r in rows:
            if r['w'] in (0.5, 1.0):
                print(f"  {r['mode']:4s} N {r['n']:2d} w {r['w']:<4} lists changed {r['lists_changed']}/400 leaders changed {r['leaders_changed']}")
        out[f'C_{tag}'] = rows
    timing = {}
    for p in sorted((RES / 'out').glob('*/timing.json')):
        timing[p.parent.name] = json.loads(p.read_text())
    print('\ntiming:', {k: v['seconds'] for k, v in timing.items()})
    out['timing'] = timing
    (RES / 'score.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())

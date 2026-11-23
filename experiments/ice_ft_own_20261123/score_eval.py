"""ICE-FT: score the evaluation jobs of the pod with the labels kept on this PC.

    .venv\\Scripts\\python.exe -X utf8 experiments\\ice_ft_own_20261123\\score_eval.py
 I (close isomers): where does each checkpoint put the true structure among its positional isomers.
 E (clean enveda-180 lists) and B (natural-product lists): tail fusion with the leader kept and leader changes.
Reads results/eval/out/<SET>_<CKPT>/ice_scores.parquet; writes results/eval/score_eval.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'ice_tims_20261123'))
from score import ci, rerank  # noqa: E402

EV = HERE / 'results' / 'eval'


def lists(job):
    p = EV / 'out' / job / 'ice_scores.parquet'
    if not p.exists():
        return None
    d = pd.read_parquet(p).sort_values(['mol', 'rank'])
    return {m: g.ice.to_numpy(float) for m, g in d.groupby('mol', sort=True)}


def main():
    out = {}
    jobs = sorted(p.parent.name for p in (EV / 'out').glob('*/ice_scores.parquet'))
    print('jobs:', jobs)
    tr = HERE / 'private' / 'I_truth.parquet'
    if tr.exists():
        t = pd.read_parquet(tr).set_index('molecule_id')
        for job in [j for j in jobs if j.startswith('I_')]:
            L = lists(job)
            rows = []
            for m, v in L.items():
                if m not in t.index:
                    continue
                tp = int(t.loc[m, 'pos'])
                if not np.isfinite(v[tp]):
                    rows.append((t.loc[m, 'group'], np.nan, len(v)))
                    continue
                x = np.where(np.isfinite(v), v, -np.inf)
                rank = 1 + int((x > x[tp]).sum()) + (int((x == x[tp]).sum()) - 1) / 2
                rows.append((t.loc[m, 'group'], rank, len(v)))
            r = pd.DataFrame(rows, columns=['group', 'rank', 'n'])
            print(f'\n#### {job}: true structure among its positional isomers')
            for g, d in list(r.groupby('group')) + [('all', r)]:
                ok = d.dropna(subset=['rank'])
                res = dict(n=int(len(d)), scored=int(len(ok)), top1=float((ok['rank'] <= 1).mean()), top3=float((ok['rank'] <= 3).mean()),
                           mrr=float((1 / ok['rank']).mean()), median_rank=float(ok['rank'].median()), candidates=float(d.n.mean()),
                           chance_top1=float((1 / d.n).mean()), chance_mrr=float(np.mean([np.mean(1 / np.arange(1, k + 1)) for k in d.n])))
                out[f'{job}|{g}'] = res
                print(f"  {g:5s} n {res['n']:4d} | top-1 {res['top1']:.1%} (chance {res['chance_top1']:.1%}) | top-3 {res['top3']:.1%} | MRR {res['mrr']:.3f} "
                      f"(chance {res['chance_mrr']:.3f}) | median rank {res['median_rank']:.0f} of {res['candidates']:.0f}")
    for S, priv in (('E', HERE / 'private' / 'E_lists.parquet'), ('B', ROOT / 'experiments' / 'ice_tims_20261123' / 'private' / 'B_lists.parquet')):
        if not priv.exists():
            continue
        bl = pd.read_parquet(priv)
        tpos = bl[bl.is_true].set_index('molecule_id').pos.to_dict()
        for job in [j for j in jobs if j.startswith(S + '_')]:
            L = lists(job)
            mols = sorted(L)
            base = np.array([1 / (tpos[m] + 1) if m in tpos else 0.0 for m in mols])
            alone = [1 + int((np.where(np.isfinite(L[m]), L[m], -np.inf) > L[m][tpos[m]]).sum()) for m in mols if m in tpos and np.isfinite(L[m][tpos[m]])]
            print(f"\n#### {job}: lists {len(mols)}, base MRR {base.mean():.4f}, top-1 {int((base == 1).sum())} | model alone top-1 {np.mean(np.array(alone) == 1):.1%}, "
                  f"MRR {np.mean(1 / np.array(alone)):.3f}")
            for mode, n, w in (('safe', 10, 0.5), ('safe', 25, 0.5), ('safe', 10, 1.0), ('free', 5, 0.5), ('free', 10, 0.5), ('free', 10, 1.0), ('free', 25, 0.5)):
                new, good, bad, moved = [], 0, 0, 0
                for m in mols:
                    o = rerank(L[m], n, w, mode)
                    tp = tpos.get(m)
                    if o[0] != 0:
                        moved += 1
                        good += tp is not None and o[0] == tp
                        bad += tp == 0
                    new.append(0.0 if tp is None else 1 / (int(np.flatnonzero(o == tp)[0]) + 1))
                d = np.array(new) - base
                res = dict(delta=float(d.mean()), ci=ci(d), up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()), leaders_moved=moved, gained=int(good), lost=int(bad))
                out[f'{job}|{mode}|N{n}|w{w}'] = res
                print(f"  {mode:4s} N {n:2d} w {w:<3} | {res['delta']:+.4f} [{res['ci'][0]:+.4f},{res['ci'][1]:+.4f}] up/down {res['up']}/{res['down']} "
                      f"| leaders moved {moved} (+{good}/-{bad})")
    (EV / 'score_eval.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

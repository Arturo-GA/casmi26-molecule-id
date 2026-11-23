"""MIST-VOTE on Codex's external panel R10b: the EXACT rules of the notebook cell applied to the real final lists of the
public base 0.501 (1.312 molecules outside MassSpecGym: 512 of R10 + 800 new, 136 of them natural products).

    .venv/Scripts/python.exe -X utf8 experiments/mist_ft_20261123/score_r10b.py [ARM ...]
Reads (read-only) experiments/r10b_external_np_0501: the lists (submission.csv), the candidate keys of the pipeline
(final_candidate_evidence.parquet) and the labels; and results/fp/fp_R_<ARM>.npz (bit probabilities per molecule and
candidate formula). The ordering function is the one inside submissions/hr_exactmass_0495/mist_cell.py.
The rules (window 10, weight 0.5, margins) were fixed before this panel was scored; nothing is tuned here.
Writes results/score_r10b.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FB = ROOT / 'experiments' / 'frigid_bench_20261123'
R = ROOT / 'experiments' / 'r10b_external_np_0501'
O = R / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
sys.path.insert(0, str(FB))
import mist_rank_score as MR  # noqa: E402

src = (ROOT / 'submissions' / 'hr_exactmass_0495' / 'mist_cell.py').read_text(encoding='utf-8')
ns = {}
exec(re.search(r'def _mist_order\(.*?\n\n\n', src, re.S).group(0), ns)
order = ns['_mist_order']
RNG = np.random.default_rng(20261123)


def ci(x):
    x = np.asarray(x, float)
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def main():
    arms = sys.argv[1:] or [a for a in ('Z', 'M050', 'M075', 'M') if (HERE / 'results' / 'fp' / f'fp_R_{a}.npz').exists()]
    lab = pd.DataFrame(json.load(open(R / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    sub = pd.read_csv(O / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles) if s}
    ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key'])
    key_of = {(m, s): k for m, s, k in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    tp, miss = {}, 0
    for m, c in lists.items():
        ks = [key_of.get((m, s)) for s in c]
        miss += sum(k is None for k in ks)
        pos = [i for i, k in enumerate(ks) if k == lab.loc[m, 'key']]
        tp[m] = pos[0] if pos else None
    mols = sorted(lists)
    base = np.array([0.0 if tp[m] is None else 1.0 / (tp[m] + 1) for m in mols])
    print(f'lists {len(mols)} | candidates without a pipeline key {miss} | base MRR {base.mean():.5f} (Codex: 0.69075) | leaders correct {int((base == 1).sum())} (Codex: 810) | answer in list {sum(tp[m] is not None for m in mols)}')
    strata = {'all': np.ones(len(mols), bool), 'new (800)': np.array([lab.loc[m, 'cohort'] == 'new' for m in mols]),
              'R10 continuity (512)': np.array([lab.loc[m, 'cohort'] != 'new' for m in mols]),
              'natural products': np.array([lab.loc[m, 'np_status'] == 'natural_product' for m in mols]),
              'new, natural products (136)': np.array([lab.loc[m, 'cohort'] == 'new' and lab.loc[m, 'np_status'] == 'natural_product' for m in mols]),
              'calibration split': np.array([lab.loc[m, 'split'] == 'calibration' for m in mols]),
              'confirmation split': np.array([lab.loc[m, 'split'] == 'confirmation' for m in mols])}
    rules = [('swap+safe', 0.2), ('swap+safe', 0.1), ('swap', 0.2), ('swap', 0.1), ('swap', 0.3), ('safe', 0.2)]
    out = {}
    for arm in arms:
        z = dict(np.load(HERE / 'results' / 'fp' / f'fp_R_{arm}.npz'))
        S = MR.mist_scores(lists, z)
        scored = np.array([np.isfinite(S[m][0][:10]).sum() >= 2 for m in mols])
        alone = MR.standalone({m: S[m] for m in mols}, tp)
        print(f"\n################ arm {arm}: lists with a MIST vote {int(scored.sum())} of {len(mols)} | MIST alone (answer in list, scored): top-1 {alone['top1']:.1%} MRR {alone['mrr']:.3f} (n {alone['n']})")
        res = dict(scored=int(scored.sum()), alone=alone)
        for mode, margin in rules:
            new, moved, gained, lost = [], [], [], []
            for m in mols:
                c = lists[m]
                v = list(S[m][0][:10]) + [float('nan')] * max(len(c) - 10, 0)
                o = order(v[:len(c)], 10, 0.5, mode, margin, 0.0) if np.isfinite(S[m][0][:10]).sum() >= 2 else list(range(len(c)))
                t = tp[m]
                new.append(0.0 if t is None else 1.0 / (o.index(t) + 1))
                moved.append(o[0] != 0)
                gained.append(o[0] != 0 and t is not None and o[0] == t)
                lost.append(o[0] != 0 and t == 0)
            new, moved, gained, lost = np.array(new), np.array(moved), np.array(gained), np.array(lost)
            d = new - base
            name = f'{mode} {margin}' if 'swap' in mode else 'safe (tail only)'
            line = f'  {name:18s}'
            res[name] = {}
            for sname, mask in strata.items():
                c95 = ci(d[mask])
                res[name][sname] = dict(n=int(mask.sum()), base=float(base[mask].mean()), delta=float(d[mask].mean()), ci95=c95, leaders_moved=int(moved[mask].sum()),
                                        gained=int(gained[mask].sum()), lost=int(lost[mask].sum()), up=int((d[mask] > 1e-9).sum()), down=int((d[mask] < -1e-9).sum()))
            for sname in ('all', 'new (800)', 'R10 continuity (512)', 'new, natural products (136)', 'confirmation split'):
                r = res[name][sname]
                line += f" | {sname}: {r['delta']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] +{r['gained']}/-{r['lost']}"
            print(line)
        out[arm] = res
    (HERE / 'results' / 'score_r10b.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

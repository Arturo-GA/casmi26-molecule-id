"""EXP101 P-2 (first-order stage audit): MRR of each per-stage snapshot of the 0.531 lineage, in pipeline order, on the
294 replays, the 250 NP and the 63 holdout; delta of each stage = MRR(state after) - MRR(state before) with bootstrap CI
and first places gained/lost. First order only: a stage's removal would also change the stages after it."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import p1  # noqa: E402

ORDER = ['submission_pre_n1c.csv', 'submission_pre_n1c_dl1.csv', 'submission_pre_dualsync.csv', 'submission_pre_apex_extlib.csv',
         'submission_pre_p5tail.csv', 'submission_pre_fr325.csv', 'submission_pre_aprior.csv', 'submission_pre_uniq.csv',
         'submission_pre_npx.csv', 'submission_pre_npf.csv', 'submission_pre_e180x.csv', 'submission_pre_support.csv', 'submission_before_vt.csv', 'submission_before_agree.csv',
         'submission_pre_overlay.csv', 'submission_pre_e160.csv', 'submission_pre_strat.csv', 'submission_pre_c2probe.csv',
         'replay_before_rank1.csv', 'FINAL']
STAGE = {'submission_pre_n1c_dl1.csv': 'N-1c (stage 6b)', 'submission_pre_dualsync.csv': 'N-1c D-L1 anchors',
         'submission_pre_apex_extlib.csv': 'Dual-mode mass sync', 'submission_pre_p5tail.csv': 'ExtLib overlay (APEX_EXTLIB)',
         'submission_pre_fr325.csv': 'P5 tail', 'submission_pre_aprior.csv': 'FR 3-25', 'submission_pre_uniq.csv': 'APRIOR',
         'submission_pre_npx.csv': 'UNIQ', 'submission_pre_npf.csv': 'NPX', 'submission_pre_e180x.csv': 'NPX/NPF',
         'submission_pre_support.csv': 'E180X', 'submission_before_vt.csv': 'cells 32-33a (analog/upstream until VT)', 'submission_before_agree.csv': 'until agree (VT)', 'submission_pre_overlay.csv': 'VT x analog agree', 'submission_pre_e160.csv': 'overlay/an2',
         'submission_pre_strat.csv': 'e160 (+late)', 'submission_pre_c2probe.csv': 'STRAT', 'replay_before_rank1.csv': 'STRAT',
         'FINAL': 'C2 rank-1 swap'}


def main():
    rng = np.random.default_rng(9001)
    res = {}
    for g in ('p294', 'np250', 'p63'):
        per = {}
        for name, (ld, d, gg) in p1.SETS.items():
            if gg != g:
                continue
            lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((p1.ROOT / ld / 'labels.json').read_bytes())}
            for f in ORDER:
                L = (p1.rd(d, 'replay_ranked.csv') or p1.rd(d, 'submission_base0531.csv')) if f == 'FINAL' else p1.rd(d, f)
                if L is None:
                    continue
                for m, t in lab.items():
                    if m in L:
                        k = [p1.mk(s) for s in L[m].split(';')[:25]]
                        per.setdefault(f, {})[m] = (1 / (k.index(t) + 1) if t in k else 0.0, k[0] == t)
        seq = [f for f in ORDER if f in per]
        out = []
        for a, b in zip(seq, seq[1:]):
            ms = sorted(set(per[a]) & set(per[b]))
            d = np.array([per[b][m][0] - per[a][m][0] for m in ms])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            out.append(dict(stage=STAGE.get(b, b), before=a, after=b, n=len(ms), mrr_after=round(float(np.mean([per[b][m][0] for m in ms])), 4),
                            d=round(float(d.mean()), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                            top1_gained=sum(per[b][m][1] and not per[a][m][1] for m in ms),
                            top1_lost=sum(per[a][m][1] and not per[b][m][1] for m in ms)))
        res[g] = out
        print(g)
        for o in out:
            print('  {stage:30s} n={n} mrr={mrr_after} d={d:+.4f} ci={ci} +{top1_gained}/-{top1_lost}'.format(**o))
    (HERE / 'p2.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

"""P5 (exploratory, not part of the adopted configuration): a gated leader change.

After the public consensus with the adopted neural mix, promote the HR top-1 candidate to rank 1 only when
  (a) its baseline rank is <= R,  and  (b) z_HR(top) - z_HR(current leader) >= tau.
tau and R are chosen on the R10 calibration split (128) and reported on R10 confirmation (384) and on the
natural-product panel (base order = public fold-safe FPNet). Output: results/p5_gate_leader_<name>.json

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p5_gate_leader.py BENCH_MODEL R10_TAG
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402
from p4_decide import panel_groups, r10_groups  # noqa: E402

A, B = 1 / 3, 2 / 3
TAUS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
RS = [2, 3, 5, 25]


def rr_gate(groups, tau, r_max):
    out, moved, good, bad = [], 0, 0, 0
    for zk, zh, ti in groups:
        order = list(RF.leader_safe_order(A * zk + B * zh))
        top = int(np.argmax(zh))
        lead = order[0]
        before = RF.rr_at25(order, ti)
        if top != lead and top < r_max and zh[top] - zh[lead] >= tau:
            order.remove(top)
            order.insert(0, top)
            moved += 1
            good += int(ti is not None and top == ti)
            bad += int(ti is not None and lead == ti)
        out.append(RF.rr_at25(order, ti) - before)
    return np.array(out), moved, good, bad


def main():
    name, tag = sys.argv[1], sys.argv[2]
    cal, conf, pan = r10_groups(tag, 'calibration'), r10_groups(tag, 'confirmation'), panel_groups(name)
    res = {'grid_calibration': {}}
    best, best_d = None, 0.0
    for tau in TAUS:
        for r in RS:
            d, moved, good, bad = rr_gate(cal, tau, r)
            res['grid_calibration'][f'tau {tau} R {r}'] = dict(delta=float(d.mean()), moved=moved, right=good, wrong=bad)
            if d.mean() > best_d + 1e-9:
                best, best_d = (tau, r), float(d.mean())
    print('R10 calibration grid (delta MRR vs adopted configuration; moved leaders: made right / broke a right one)')
    for tau in TAUS:
        print(f'  tau {tau}: ' + '  '.join(
            f"R{r}: {res['grid_calibration'][f'tau {tau} R {r}']['delta']:+.4f} "
            f"({res['grid_calibration'][f'tau {tau} R {r}']['moved']}: +{res['grid_calibration'][f'tau {tau} R {r}']['right']}/"
            f"-{res['grid_calibration'][f'tau {tau} R {r}']['wrong']})" for r in RS))
    res['chosen_on_calibration'] = best
    print('chosen on calibration:', best, 'delta', round(best_d, 4))
    for label, groups in (('R10 confirmation 384', conf), ('natural-product panel 207 (FPNet order)', pan)):
        block = {}
        for tau in TAUS:
            for r in RS:
                d, moved, good, bad = rr_gate(groups, tau, r)
                m, ci = RF.paired_ci(d)
                block[f'tau {tau} R {r}'] = dict(delta=m, ci95=ci, moved=moved, right=good, wrong=bad)
        res[label] = block
        print(label)
        for tau in TAUS:
            print(f'  tau {tau}: ' + '  '.join(
                f"R{r}: {block[f'tau {tau} R {r}']['delta']:+.4f} ({block[f'tau {tau} R {r}']['moved']}: "
                f"+{block[f'tau {tau} R {r}']['right']}/-{block[f'tau {tau} R {r}']['wrong']})" for r in RS))
        if best:
            k = f'tau {best[0]} R {best[1]}'
            print(f"  -> calibration choice {k}: {block[k]['delta']:+.4f} [{block[k]['ci95'][0]:+.4f},{block[k]['ci95'][1]:+.4f}]")
    (OUT / f'p5_gate_leader_{name}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

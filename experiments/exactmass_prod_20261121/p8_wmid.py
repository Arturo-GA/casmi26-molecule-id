"""P8: weight of the neural score on ranks 2-25 (w_mid) once the HR member is in the ensemble; w_top stays 0.25.
Same panels and reference as p4_decide.py (reference = public configuration: rule .25/.75, kit only).
    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p8_wmid.py BENCH_MODEL R10_TAG
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402
from p4_decide import panel_groups, r10_groups  # noqa: E402

WMID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
MIX = {'kit 1/3 + HR 2/3': (1 / 3, 2 / 3), 'HR only': (0.0, 1.0)}


def main():
    name, tag = sys.argv[1], sys.argv[2]
    out = {}
    for label, groups in (('B2 natural-product panel', panel_groups(name)), ('B3 R10 all 512', r10_groups(tag)),
                          ('B3 R10 confirmation 384', r10_groups(tag, 'confirmation'))):
        ref = np.array([RF.rr_at25(RF.leader_safe_order(zk), ti) for zk, zh, ti in groups])
        adopted = np.array([RF.rr_at25(RF.leader_safe_order(zk / 3 + 2 * zh / 3), ti) for zk, zh, ti in groups])
        print(f'{label}: n={len(groups)} public {ref.mean():.4f} adopted {adopted.mean():.4f}')
        out[label] = {}
        for mn, (a, b) in MIX.items():
            line = f'   {mn:18s}'
            for wm in WMID:
                rr = np.array([RF.rr_at25(RF.leader_safe_order(a * zk + b * zh, 0.25, wm), ti) for zk, zh, ti in groups])
                d, ci = RF.paired_ci(rr - adopted)
                out[label][f'{mn} | w_mid {wm}'] = dict(mrr=float(rr.mean()), delta_vs_adopted=d, ci95=ci)
                line += f' | {wm}: {d:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}]'
            print(line)
    (HERE / 'results' / f'p8_wmid_{name}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

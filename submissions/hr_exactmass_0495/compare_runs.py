"""Compara las listas de dos corridas de Kaggle (por ejemplo control de la base vs integrado) en las moleculas
procesadas. Para cada archivo de etapa comun dice cuantas listas cambian, en que puestos y si cambia el conjunto.

usage: .venv/Scripts/python.exe -I submissions/hr_exactmass_0495/compare_runs.py base_v1 e2_v1
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STAGES = ['submission_baseline0465.csv', 'submission_public0466.csv', 'submission_control_V2.csv',
          'submission_before_mass_lead.csv', 'submission_pre_n035net.csv', 'submission_pre_apex_extlib.csv', 'submission.csv']


def lists(path):
    f = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {m: s.split(';') for m, s in zip(f.molecule_id, f.smiles)}


def main():
    a, b = (HERE / 'kaggle_out' / x for x in sys.argv[1:3])
    ev = pd.read_parquet(a / 'frozen_candidate_evidence.parquet')
    mols = sorted(ev[ev.processed.astype(bool)].molecule_id.astype(str).unique())
    out = {}
    for st in STAGES:
        if not ((a / st).is_file() and (b / st).is_file()):
            continue
        la, lb = lists(a / st), lists(b / st)
        same = top1 = top2 = sets = 0
        moved = []
        for m in mols:
            x, y = la[m], lb[m]
            same += x == y
            top1 += x[0] != y[0]
            top2 += len(x) > 1 and len(y) > 1 and x[1] != y[1]
            sets += set(x) != set(y)
            moved.append(sum(p != q for p, q in zip(x, y)))
        out[st] = dict(molecules=len(mols), identical=int(same), leader_differs=int(top1), rank2_differs=int(top2),
                       candidate_set_differs=int(sets), mean_positions_differ=round(sum(moved) / len(moved), 1))
        print(f'{st:34s} identical {same:2d}/{len(mols)} | leader differs {top1} | rank 2 differs {top2} | '
              f'set differs {sets} | positions differing (mean) {sum(moved) / len(moved):.1f}')
    (HERE / 'kaggle_out' / f'compare_{sys.argv[1]}_vs_{sys.argv[2]}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

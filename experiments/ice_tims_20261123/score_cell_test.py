"""ICE-TIMS: score the files that the notebook cell itself produced on the pod for the R10 lists (labels stay here).
They must reproduce the offline replay (score.py / control_pipeline_ice.py).

    .venv\\Scripts\\python.exe -X utf8 score_cell_test.py        (from this folder)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import R10, RES, ci

HERE = Path(__file__).resolve().parent


def main():
    keys = json.load(open(R10 / 'post_run_candidate_keys.json'))
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    base = pd.read_csv(HERE / 'payload' / 'A_sub.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles

    def rr(series):
        out = {}
        for m, s in series.items():
            pos = [i for i, x in enumerate(s.split(';')) if keys.get(x) == labels[m]['key']]
            out[m] = 1.0 / (pos[0] + 1) if pos else 0.0
        return pd.Series(out)

    b = rr(base)
    conf = np.array([labels[m]['split'] == 'confirmation' for m in b.index])
    res = {}
    for p in sorted((RES / 'out_cell').glob('*.csv')):
        d = pd.read_csv(p, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.reindex(b.index)
        same_sets = all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(base.reindex(b.index), d))
        lead = int(sum(x.split(';')[0] != y.split(';')[0] for x, y in zip(base.reindex(b.index), d)))
        n = rr(d)
        dl = (n - b).to_numpy()
        res[p.stem] = dict(base=float(b.mean()), mrr=float(n.mean()), delta=float(dl.mean()), ci=ci(dl), delta_conf=float(dl[conf].mean()), ci_conf=ci(dl[conf]),
                           up=int((dl > 1e-9).sum()), down=int((dl < -1e-9).sum()), same_candidate_sets=bool(same_sets), leaders_changed=lead)
        r = res[p.stem]
        print(f"{p.stem:8s} | {r['base']:.4f} -> {r['mrr']:.4f} ({r['delta']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]) | confirmation {r['delta_conf']:+.4f} "
              f"[{r['ci_conf'][0]:+.4f},{r['ci_conf'][1]:+.4f}] | up/down {r['up']}/{r['down']} | same sets {same_sets} | leaders changed {lead}")
    (RES / 'cell_test.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

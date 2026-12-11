"""Paired comparison of two replay lists (exp100/out/<a> vs <b>) on the 607 panel: MRR, delta with CI, firsts."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
LAB = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text())


def mrr(p):
    d = pd.read_csv(ROOT / 'exp100/out' / p, dtype=str, keep_default_na=False)
    out = {}
    for m, s in d.iloc[:, :2].values:
        if m in LAB:
            k = []
            for x in s.split(';')[:25]:
                try:
                    k.append(metric_key(x))
                except Exception:  # noqa: BLE001
                    k.append(None)
            t = LAB[m][0]
            out[m] = 1 / (k.index(t) + 1) if t in k else 0.0
    return out


a, b = mrr(sys.argv[1]), mrr(sys.argv[2])
rng = np.random.default_rng(1)
for g in ('p294', 'np250', 'p63'):
    ms = [m for m in a if m in b and LAB[m][1] == g]
    x = np.array([a[m] for m in ms]); y = np.array([b[m] for m in ms]); d = y - x
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(g, len(ms), round(x.mean(), 4), '->', round(y.mean(), 4), f'd={d.mean():+.4f}',
          [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)], f'+{int(((y == 1) & (x < 1)).sum())}/-{int(((x == 1) & (y < 1)).sum())}')

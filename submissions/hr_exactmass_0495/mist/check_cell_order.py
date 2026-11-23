"""MIST-VOTE: the ordering function of the notebook cell against the functions used to measure it locally.

    .venv/Scripts/python.exe -X utf8 submissions/hr_exactmass_0495/mist/check_cell_order.py [ARM] [SET ...]
Reads experiments/mist_ft_20261123/private/rank_<SET>_<ARM>.parquet (voter score of every candidate of every list)
and checks, list by list: 'safe' and 'free' equal the FM-TAIL arithmetic (experiments/ice_tims_20261123/score.py),
'swap' moves exactly the leaders the local rule moves, and no mode changes a candidate set.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'ice_tims_20261123'))
from score import rerank  # noqa: E402

src = (HERE.parent / 'mist_cell.py').read_text(encoding='utf-8')
fn = re.search(r'def _mist_order\(.*?\n\n\n', src, re.S).group(0)
ns = {}
exec(fn, ns)
order = ns['_mist_order']


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else 'Z'
    sets = sys.argv[2:] or ['E', 'A', 'B', 'C']
    for s in sets:
        p = ROOT / 'experiments' / 'mist_ft_20261123' / 'private' / f'rank_{s}_{arm}.parquet'
        if not p.exists():
            continue
        d = pd.read_parquet(p).sort_values(['molecule_id', 'pos'])
        n_lists = bad = swaps = swaps_ref = 0
        for _, g in d.groupby('molecule_id'):
            v = g.mist.to_numpy(float)
            L = len(v)
            n_lists += 1
            for n, w in ((10, 0.5), (25, 1.0)):
                vv = np.where(np.arange(L) < n, v, np.nan)
                for mode in ('safe', 'free'):
                    a = order(list(vv), n, w, mode, 0.2, 0.0)
                    b = rerank(vv, n, w, mode).tolist()
                    bad += a != b or sorted(a) != list(range(L))
            for margin, tau in ((0.1, 0.0), (0.2, 0.0), (0.2, 0.6)):
                a = order(list(v), 10, 0.5, 'swap', margin, tau)
                x = v[:10]
                ref = 0
                if np.isfinite(x[0]) and np.isfinite(x).sum() >= 2:
                    bb = int(np.nanargmax(x))
                    if bb != 0 and x[bb] >= tau and x[bb] - x[0] >= margin:
                        ref = bb
                bad += a[0] != ref or sorted(a) != list(range(L)) or [i for i in a if i != ref] != [i for i in range(L) if i != ref]
                swaps += a[0] != 0
                swaps_ref += ref != 0
            c = order(list(v), 10, 0.5, 'swap+safe', 0.2, 0.0)
            bad += sorted(c) != list(range(L)) or c[0] != order(list(v), 10, 0.5, 'swap', 0.2, 0.0)[0]
        print(f'{s} arm {arm}: lists {n_lists} | disagreements {bad} | leaders moved by the swap rules {swaps} (reference {swaps_ref})')
        assert bad == 0


if __name__ == '__main__':
    main()

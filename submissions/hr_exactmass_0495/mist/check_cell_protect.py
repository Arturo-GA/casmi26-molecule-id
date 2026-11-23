"""MIST-VOTE: the submission written by the notebook cell (with leader protection) against the order computed locally.

    .venv/Scripts/python.exe -X utf8 submissions/hr_exactmass_0495/mist/check_cell_protect.py CELL.csv ORIGINAL.csv PRE_APEX.csv FP.npz MODE MARGIN PROTECT
PRE_APEX.csv may be "-" (no stage file: every leader is kept). The local order uses the reference fingerprints
(mist_fp.py) and the same ordering function and protection rule as the cell.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'frigid_bench_20261123'))
import mist_rank_score as MR  # noqa: E402

src = (HERE.parent / 'mist_cell.py').read_text(encoding='utf-8')
ns = {}
exec(re.search(r'def _mist_order\(.*?\n\n\n', src, re.S).group(0), ns)


def main():
    cell, orig, pre, fp, mode, margin, protect = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], float(sys.argv[6]), sys.argv[7]
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    a, o = rd(cell), rd(orig)
    assert list(a.molecule_id) == list(o.molecule_id)
    lists = {m: s.split(';') for m, s in zip(o.molecule_id, o.smiles)}
    prev = None
    if pre != '-':
        q = rd(pre)
        prev = {m: s.split(';') for m, s in zip(q.molecule_id, q.smiles)}
    S = MR.mist_scores(lists, dict(np.load(fp)))
    same = lead_cell = lead_ref = lead_both = kept = 0
    for m, s in zip(a.molecule_id, a.smiles):
        got, c = s.split(';'), lists[m]
        exp = c
        if len(c) >= 2 and np.isfinite(S[m][0][:10]).sum() >= 2:
            md = mode
            if protect != 'none' and 'swap' in mode:
                b = None if prev is None else prev.get(m)
                if b is None or (c[0] not in b if protect == 'Q2' else c[0] != b[0]):
                    kept += 1
                    md = 'safe' if 'safe' in mode else None
            if md:
                v = list(S[m][0][:10]) + [float('nan')] * max(len(c) - 10, 0)
                exp = [c[i] for i in ns['_mist_order'](v[:len(c)], 10, 0.5, md, margin, 0.0)]
        assert sorted(got) == sorted(c)
        same += got == exp
        lead_cell += got[0] != c[0]
        lead_ref += exp[0] != c[0]
        lead_both += got[0] != c[0] and got[0] == exp[0]
    print(f'lists {len(a)} | identical to the local order {same} | leaders kept by the protection {kept} | leaders moved: cell {lead_cell}, local {lead_ref}, same new leader {lead_both}')


if __name__ == '__main__':
    main()

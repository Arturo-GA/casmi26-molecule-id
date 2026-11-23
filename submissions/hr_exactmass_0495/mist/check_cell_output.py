"""MIST-VOTE: the submission written by the notebook cell on the pod against the order computed locally from the
reference fingerprints (mist_fp.py) of the same checkpoint.

    .venv/Scripts/python.exe -X utf8 submissions/hr_exactmass_0495/mist/check_cell_output.py CELL_SUBMISSION.csv ORIGINAL_SUB.csv FP.npz MODE MARGIN
The two paths compute the scores independently (standalone module on GPU vs repository functions on CPU, probabilities
stored as float16), so a few lists whose decision sits on a threshold may differ; the report counts them.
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
    cell, orig, fp, mode, margin = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
    a = pd.read_csv(cell, dtype=str, keep_default_na=False)
    o = pd.read_csv(orig, dtype=str, keep_default_na=False)
    assert list(a.molecule_id) == list(o.molecule_id)
    lists = {m: s.split(';') for m, s in zip(o.molecule_id, o.smiles)}
    S = MR.mist_scores(lists, dict(np.load(fp)))
    same = lead_cell = lead_ref = lead_both = 0
    for m, s in zip(a.molecule_id, a.smiles):
        got = s.split(';')
        c = lists[m]
        v = list(S[m][0][:10]) + [float('nan')] * max(len(c) - 10, 0)
        exp = [c[i] for i in ns['_mist_order'](v[:len(c)], 10, 0.5, mode, margin, 0.0)] if np.isfinite(S[m][0][:10]).sum() >= 2 else c
        assert sorted(got) == sorted(c)
        same += got == exp
        lead_cell += got[0] != c[0]
        lead_ref += exp[0] != c[0]
        lead_both += got[0] != c[0] and got[0] == exp[0]
    print(f'lists {len(a)} | identical to the local order {same} | leaders moved: cell {lead_cell}, local {lead_ref}, same new leader {lead_both}')


if __name__ == '__main__':
    main()

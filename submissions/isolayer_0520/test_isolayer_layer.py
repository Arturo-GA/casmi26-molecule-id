"""Local check: isolayer.layer_one reproduces the bench simulation of the protected layer (isolayer_0520).

For every bench query, the top-25 list of base A and of base B is rebuilt from the cached bench scores, the
out-of-fold IR2L scores of run_iso_libir.py (seeds 0, 1) are attached to the truth-formula rows (as in the bench),
isolayer.layer_one re-orders the list (it acts on every same-formula group; the others have no score and keep their
order), and the reciprocal rank of the answer is compared with run_iso_layer.layer_rr + run_iso_protect
(LAM 2, GAP 0.05). Also checks that the candidate set never changes and that groups without scores never move.
Run: .venv\\Scripts\\python.exe submissions\\isolayer_0520\\test_isolayer_layer.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'experiments' / 'sigbench_20261202'
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('V3CODE', str(EXP / 'data' / 'code'))
import bench as B  # noqa: E402
from run_iso_layer import positions, rr_from_pos, layer_rr  # noqa: E402
from run_iso_protect import protected_leaders  # noqa: E402
import isolayer as IL  # noqa: E402


def main():
    q, c, feats = B.load()
    qid = c.qid.values
    truth = c.is_truth.values.astype(bool)
    allq = q.qid.values
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    irs = pd.read_parquet(EXP / 'results' / 'iso_layer' / 'libir_scores.parquet')
    m = c[['qid', 'pid']].merge(irs[['qid', 'pid', 'IR2L']], on=['qid', 'pid'], how='left')
    ir = np.where(grp, m.IR2L.values, np.nan)
    lm = np.nan_to_num(c.lib_max.values.astype(float), nan=0.0)
    for bname, f in [('A', 'base.npy'), ('B', 'base_full_nolib.npy')]:
        bs = np.load(Path(B.CACHE) / f)
        pos = positions(qid, bs)
        pl = protected_leaders(qid, pos, grp, lm, IL.GAP)
        rr_bench = layer_rr(qid, pos, grp & ~pl, truth, ir, IL.LAM, allq)
        d = pd.DataFrame({'qid': qid, 'pos': pos, 'formula': c.formula.values, 'ir': ir, 'lm': c.lib_max.values,
                          'truth': truth, 'grp': grp})
        d = d[d.pos <= IL.TOPN].sort_values(['qid', 'pos'])
        rr_new, moved_other, n_moved, n_groups = {}, 0, 0, 0
        for k, g in d.groupby('qid', sort=False):
            order, rep = IL.layer_one(g.formula.tolist(), g.ir.values, g.lm.values)
            assert sorted(order) == list(range(len(g))), 'candidate set changed'
            n_moved += rep['moved']; n_groups += rep['groups']
            gg = g.reset_index(drop=True).iloc[order].reset_index(drop=True)
            t = np.flatnonzero(gg.truth.values)
            rr_new[k] = 1.0 / (t[0] + 1) if len(t) else 0.0
            # rows of groups without scores must keep their slot
            keep = ~g.grp.values
            moved_other += int((np.asarray(order)[keep] != np.arange(len(g))[keep]).sum())
        rr_new = pd.Series(rr_new).reindex(allq).fillna(0.0)
        diff = np.abs(rr_new.values - rr_bench.values)
        base = rr_from_pos(qid, pos, truth, allq)
        print(f'[{bname}] queries {len(allq)}, groups {n_groups}, slots moved {n_moved}, '
              f'max |RR diff| vs bench {diff.max():.3g} ({int((diff > 1e-12).sum())} queries differ), '
              f'unscored groups moved {moved_other}; MRR base {base.mean():.4f} -> layer {rr_new.mean():.4f} '
              f'(bench {rr_bench.mean():.4f})')
        assert diff.max() < 1e-12 and moved_other == 0
    print('PASS')


if __name__ == '__main__':
    main()

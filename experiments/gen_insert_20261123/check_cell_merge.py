"""GEN-INSERT: the merge function of the notebook cell against the offline scorer.

    .venv/Scripts/python.exe -I -X utf8 experiments/gen_insert_20261123/check_cell_merge.py [TAU ...]
Takes `_gen_merge` out of submissions/hr_exactmass_0495/gen_cell.py, applies it to the real lists of panel R with the
generator output of the pod (formula of the leader, similarity order) and compares, rule by rule, the number of
insertions and the paired MRR change on the real lists with what score.py stored in results/score_R_M050.json.
Any difference means the cell and the measurement are not the same rule.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location('gins_score', HERE / 'score.py')      # not as `score`: another module of that name is imported inside
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

src = (ROOT / 'submissions' / 'hr_exactmass_0495' / 'gen_cell.py').read_text(encoding='utf-8')
ns = {}
exec(re.search(r'def _gen_merge\(.*?\n\n\n', src, re.S).group(0), ns)
merge = ns['_gen_merge']


def main():
    taus = [float(x) for x in sys.argv[1:]] or [0.5, 0.6, 0.7, 0.8]
    RP = S.RP
    lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    L = pd.read_parquet(HERE / 'private' / 'lists_R.parquet').sort_values(['molecule_id', 'pos'])
    forms = pd.read_parquet(HERE / 'private' / 'formulas_R.parquet').set_index('molecule_id')
    lists = {m: g.smiles.tolist() for m, g in L.groupby('molecule_id')}
    O = RP / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
    ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key'])
    key_of = {(m, s): k for m, s, k in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    gen = S.load_gen('R')
    ref = json.loads((HERE / 'results' / 'score_R_M050.json').read_text(encoding='utf-8'))['rules']
    mols = sorted(lists)
    ok_all = True
    for promote in (False, True):
        for b in (2, 1):
            for tau in taus:
                d, ins, pro = [], 0, 0
                for m in mols:
                    lst = lists[m]
                    t = None if forms.loc[m, 'tp'] < 0 else int(forms.loc[m, 'tp'])
                    base = 0.0 if t is None else 1.0 / (t + 1)
                    rec = gen.get((m, 'M050', forms.loc[m, 'F1']))
                    new = lst
                    if rec is not None:
                        preds = [[smi, cb, tani, True, key] for tani, cb, smi, key in S.ranked(rec, b)]
                        keys = [S.cand_c(s)[2] for s in lst]
                        new, act = merge(lst, keys, preds, tau, 'sim', promote, 0, lambda s: 0)
                        ins += act == 'inserted'
                        pro += act == 'promoted'
                    # reciprocal rank of the truth in the new list: by position of the original entry, or the inserted one
                    tk = {lab.loc[m, 'key'], lab.loc[m, 'plain_key']}
                    rr = 0.0
                    for i, s in enumerate(new):
                        hit = (s in lst and t is not None and lst.index(s) == t) or (s not in lst and S.cand_c(s)[2] in tk)
                        if hit:
                            rr = 1.0 / (i + 1)
                            break
                    d.append(rr - base)
                name = f"F1 n{32 * b:<3d} sim  sim>={tau:.1f}  margin>=none {'promote' if promote else 'insert '}"
                r = ref.get(name)
                got = float(np.mean(d))
                # the offline scorer also treats a candidate as "in the list" when it matches the PIPELINE key of a list entry
                same = r is not None and abs(got - r['all']['real']) < 1e-9 and ins == r['ins_real']
                ok_all &= bool(same)
                print(f"{name} | cell: inserted {ins} promoted {pro} real {got:+.6f} | scorer: inserted {r['ins_real'] if r else None} real {r['all']['real'] if r else float('nan'):+.6f} | {'SAME' if same else 'DIFFERENT'}")
    print('CELL MERGE EQUALS THE SCORER' if ok_all else 'DIFFERENCES FOUND')


if __name__ == '__main__':
    main()

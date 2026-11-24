"""GEN-INSERT: check the output of the notebook cell after a rehearsal (pod, Kaggle-like environment).

    .venv/Scripts/python.exe -I -X utf8 experiments/gen_insert_20261123/check_cell_output.py DIR TAU [promote] [max_heavy]
DIR holds submission.csv, submission_pre_gen.csv, gen_insert_out.jsonl and gen_insert_report.json as the cell wrote
them. Checks: the report says applied without error; no leader changed; every changed list is the old list with one
new structure at rank 2 that was not in it (or, with promote, one entry moved up to rank 2); nothing above 25 entries;
replaying `_gen_merge` (taken from the cell source) on the saved generator output reproduces the cell's CSV row by row.
With the labels of panel R on this PC it also says how many inserted structures are the answer (information only).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_K = {}


def key(s):
    if s not in _K:
        m = Chem.MolFromSmiles(s)
        _K[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
    return _K[s]


def heavy(s):
    m = Chem.MolFromSmiles(s)
    return m.GetNumHeavyAtoms() if m is not None else 999


def main():
    d, tau = Path(sys.argv[1]), float(sys.argv[2])
    promote = 'promote' in sys.argv[3:]
    caps = [int(a) for a in sys.argv[3:] if a.isdigit()]
    cap = caps[0] if caps else 0
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    s, pre = rd(d / 'submission.csv'), rd(d / 'submission_pre_gen.csv')
    rep = json.loads((d / 'gen_insert_report.json').read_text(encoding='utf-8'))
    gen = {}
    for l in (d / 'gen_insert_out.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(l)
        gen[r['molecule_id']] = r
    src = (ROOT / 'submissions' / 'hr_exactmass_0495' / 'gen_cell.py').read_text(encoding='utf-8')
    ns = {}
    exec(re.search(r'def _gen_merge\(.*?\n\n\n', src, re.S).group(0), ns)
    merge = ns['_gen_merge']
    lab = None
    lp = ROOT / 'experiments' / 'r10b_external_np_0501' / 'panel' / 'labels' / 'all_labels.json'
    if lp.exists():
        lab = pd.DataFrame(json.load(open(lp, encoding='utf-8'))).set_index('molecule_id')
    m = s.merge(pre, on='molecule_id', suffixes=('', '_pre'))
    same = ins = pro = right = 0
    shape_ok = True
    for r in m.itertuples(index=False):
        old, new = r.smiles_pre.split(';'), r.smiles.split(';')
        g = gen.get(r.molecule_id)
        exp, act = old, 'none'
        if g and g.get('preds') and len(old) >= 2:
            exp, act = merge(old, [key(x) for x in old], g['preds'], tau, rep.get('order', 'sim'), promote, cap, heavy)
        same += exp == new
        ins += act == 'inserted'
        pro += act == 'promoted'
        shape_ok &= new[0] == old[0] and len(new) <= 25 and len(set(new)) == len(new)
        if new != old:
            added = [x for x in new if x not in old]
            if added:
                shape_ok &= len(added) == 1 and new[1] == added[0] and key(added[0]) not in {key(x) for x in old} and [x for x in new if x != added[0]] == old[:len(new) - 1]
                if lab is not None and r.molecule_id in lab.index:
                    right += key(added[0]) in {lab.loc[r.molecule_id, 'key'], lab.loc[r.molecule_id, 'plain_key']}
            else:
                shape_ok &= sorted(new) == sorted(old) and promote
    checks = dict(applied=rep.get('applied') is True and 'error' not in rep, rows_equal=len(m) == len(s) == len(pre), replay_equals_output=same == len(m),
                  lists_keep_their_leader_and_shape=bool(shape_ok), counts_match_report=ins == rep.get('inserted') and pro == rep.get('promoted'),
                  every_row_generated=rep.get('generated') == rep.get('rows'))
    print(json.dumps(dict(checks=checks, lists=len(m), changed=int((m.smiles != m.smiles_pre).sum()), inserted=ins, promoted=pro, inserted_that_are_the_answer=right,
                          report={k: rep.get(k) for k in ('gpus', 'rows', 'generated', 'row_seconds_median', 'row_seconds_max', 'setup_seconds', 'generation_seconds', 'seconds', 'worker_exit')}), indent=1))
    print('CELL OUTPUT OK' if all(checks.values()) else 'CELL OUTPUT CHECK FAILED: ' + str([k for k, v in checks.items() if not v]))


if __name__ == '__main__':
    main()

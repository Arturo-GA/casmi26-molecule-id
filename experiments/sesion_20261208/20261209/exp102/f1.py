"""EXP102 F-1: the table for choosing the second final.

For every completed submission that has a local counterpart, three numbers:
  - MRR@25 on the 357 leakage-free panel molecules (p294 + p63). np250 is excluded on purpose: 248 of its
    250 truths are in the official train, so it measures memory, not skill.
  - how many rank-1 heads differ from the 0.532 base, on the panel.
  - how many rank-1 heads differ from the 0.532 base on the VISIBLE TEST, read from the kernels' own
    submitted CSVs (filled in by f1b.py once those downloads finish).

Two kinds of local counterpart, and they are not equally strong:
  * exact replicas - w_base is 59637501 and w_nostrat is 59681180, same configuration, whole pipeline.
  * VT reconstructions - the three VT submissions differ from the base only in the VT merge rule, so
    re-running that one stage offline (exp101/v1.py's method) gives the right DELTA between them, but the
    absolute MRR is of the pre-FRNet/pre-tail state, not of the submitted file. Marked as such.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
sys.path.insert(0, r'C:\Users\MSI\AppData\Local\Temp\claude\s\265657665645\scratchpad')
import p7  # noqa: E402
import vt_core  # noqa: E402

W = ROOT / 'exp100/out'
CLEAN = {m for m in p7.LAB if p7.LAB[m][1] != 'np250'}


def lists_of(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {m: [t for t in s.split(';') if t][:25] for m, s in d.iloc[:, :2].values if m in p7.LAB}


def report(name, L, base, note=''):
    ms = [m for m in L if m in CLEAN]
    mrr = float(np.mean([p7.rr([p7.mk(s) for s in L[m]], p7.LAB[m][0]) for m in ms]))
    h = sum(1 for m in L if m in base and L[m][:1] != base[m][:1])
    hc = sum(1 for m in L if m in base and m in CLEAN and L[m][:1] != base[m][:1])
    print(f'{name:22s} | clean MRR {mrr:.5f} | heads differ from base: {h:3d} of 607, '
          f'{hc:3d} of the 357 clean {note}', flush=True)
    return mrr, h, hc


def main():
    base = lists_of(W / 'w_base/submission.csv')
    print(f'base = 59637501 (public 0.532), {len(base)} panel molecules, '
          f'{len(CLEAN & set(base))} of them leakage-free\n')
    report('59637501 base', base, base, '(reference)')
    for tag, sub in (('59681180 sin STRAT', 'w_nostrat'), ('(sin VT, no enviado)', 'w_novt')):
        p = W / sub / 'submission.csv'
        if p.is_file():
            report(tag, lists_of(p), base, f'[exact replica {sub}]')

    # --- the three VT submissions, reconstructed at the VT stage only ---
    Wb = W / 'w_base'
    R = json.loads((Wb / 'vt_lists.json').read_text())
    pre = pd.read_csv(Wb / 'submission_before_vt.csv', dtype=str, keep_default_na=False)
    lm = pd.read_parquet(Wb / 'frozen_candidate_evidence.parquet',
                         columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
    pr = dict(pd.read_csv(Wb / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    cur = dict(pd.read_csv(Wb / 'submission_pre_uniq.csv', dtype=str, keep_default_na=False).values)
    te = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet',
                         columns=['molecule_id', 'ionization_mode'])
    po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')) \
           .groupby('molecule_id').p.all().to_dict()

    def same(a, b):
        return a.split(';')[0] == b.split(';')[0]

    rest = {str(m) for m, x in zip(pre.molecule_id, pre.smiles)
            if not lm.get(m, 0.0) >= 0.825 and same(pr.get(m, x), cur.get(m, x)) and bool(po.get(m, False))}
    BASE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'fill': [3, 8], 'cmp1': True}
    ARMS = {
        'VT base (en 59637501)': (BASE, 'notrestpos'),
        '59724575 VT todas': (BASE, None),
        '59721959 VT c05': (dict(BASE, c=0.5, c1=1.0), 'notrestpos'),
        '59724571 VT c05 todas': (dict(BASE, c=0.5, c1=1.0), None),
    }
    print('\nreconstruction of the VT stage only (absolute MRR is pre-FRNet, the DELTA is what counts)')
    ref = None
    for name, (rule, st) in ARMS.items():
        out = {}
        for m, x in zip(pre.molecule_id, pre.smiles):
            L = [t for t in x.split(';') if t][:25]
            d = R.get(str(m))
            out[m] = L if (d is None or (st == 'notrestpos' and str(m) in rest)) else vt_core.merge(L, d, rule)
        out = {m: v for m, v in out.items() if m in p7.LAB}
        if ref is None:
            ref = out
        ms = [m for m in out if m in CLEAN]
        mrr = float(np.mean([p7.rr([p7.mk(s) for s in out[m]], p7.LAB[m][0]) for m in ms]))
        h = sum(1 for m in out if out[m][:1] != ref[m][:1])
        hc = sum(1 for m in out if m in CLEAN and out[m][:1] != ref[m][:1])
        print(f'{name:22s} | clean MRR {mrr:.5f} | heads differ from the VT base: {h:3d} of 607, '
              f'{hc:3d} of the 357 clean')


if __name__ == '__main__':
    main()

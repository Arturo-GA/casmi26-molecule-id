"""26-nov FIX3 variants: compare the smoke-run outputs of one variant with the FIX3 smoke run (v_gen_fix3_0509_v1).

The pipeline is deterministic between runs, so every stage snapshot BEFORE the changed stage must be byte-identical; only the
stages after it may differ. For the no-GEN variant the final submission must equal FIX3's pre-GEN snapshot. Also checks that
the submission is a valid CSV. Exit 0 only if every check passes.

    .venv/Scripts/python.exe -I -X utf8 submissions/hr_exactmass_0495/check_variant.py CODE NAME
CODE: R (VT reproducible), K (APRIOR keep1 False), A (A1 inside VT), G (GEN tau 0.8), N (no GEN); NAME: folder in kaggle_out.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
OUT = H / 'kaggle_out'
REF = OUT / 'v_gen_fix3_0509_v1'
# stage snapshots that may differ from FIX3, per variant (everything else must be identical)
MAY_DIFFER = {'R': {'submission_pre_gen.csv', 'submission.csv'},
              'A': {'submission_pre_gen.csv', 'submission.csv'},
              'K': {'submission_pre_npx.csv', 'submission_pre_e180x.csv', 'submission_before_vt.csv', 'submission_pre_gen.csv',
                    'submission.csv'},
              'G': {'submission.csv'},
              'N': {'submission.csv'}}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    code, name = sys.argv[1], sys.argv[2]
    var = OUT / name
    fails, report = [], {'code': code, 'name': name}
    ref_files = sorted(p.name for p in REF.glob('submission*.csv'))
    var_files = sorted(p.name for p in var.glob('submission*.csv'))
    expected_missing = {'submission_pre_gen.csv'} if code == 'N' else set()
    missing = sorted(set(ref_files) - set(var_files) - expected_missing)
    if missing:
        fails.append(f'missing stage files: {missing}')
    differ = sorted(f for f in set(ref_files) & set(var_files) if sha(REF / f) != sha(var / f))
    report['differing_stages'] = differ
    bad = [f for f in differ if f not in MAY_DIFFER[code]]
    if bad:
        fails.append(f'stages that must be identical differ: {bad}')
    if code == 'N':
        same = sha(var / 'submission.csv') == sha(REF / 'submission_pre_gen.csv')
        report['nogen_final_equals_fix3_pre_gen'] = same
        if not same:
            fails.append('no-GEN final differs from the FIX3 pre-GEN snapshot')
    # valid submission
    sub = pd.read_csv(var / 'submission.csv', dtype=str, keep_default_na=False)
    sample = pd.read_csv(H.parents[1] / 'data' / 'sample_submission.csv', dtype=str, keep_default_na=False)
    lists = sub.smiles.str.split(';')
    checks = dict(columns=list(sub.columns) == ['molecule_id', 'smiles'], rows_unique=sub.molecule_id.is_unique and len(sub) == len(sample),
                  ids_equal_sample=set(sub.molecule_id) == set(sample.molecule_id), no_empty=bool((sub.smiles.str.len() > 0).all()),
                  at_most_25=bool((lists.str.len() <= 25).all()), no_repeats=bool(lists.map(lambda l: len(l) == len(set(l))).all()))
    report['csv_checks'] = checks
    fails += [f'csv check failed: {k}' for k, v in checks.items() if not v]
    # what changed in the final lists of the smoke molecules
    ref_final = pd.read_csv(REF / 'submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    vf = sub.set_index('molecule_id').smiles.reindex(ref_final.index)
    report['final_lists_changed_vs_fix3'] = int((vf != ref_final).sum())
    report['final_leaders_changed_vs_fix3'] = int((vf.str.split(';').str[0] != ref_final.str.split(';').str[0]).sum())
    report['fails'] = fails
    print(json.dumps(report, indent=1))
    print('CHECK_VARIANT', 'PASS' if not fails else 'FAIL', code, name)
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()

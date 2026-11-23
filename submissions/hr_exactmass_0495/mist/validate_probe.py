"""MIST-VOTE: validate the Kaggle smoke run of a probe notebook before it may be submitted.

    .venv/Scripts/python.exe -I -X utf8 submissions/hr_exactmass_0495/mist/validate_probe.py SLUG DEST_NAME EXPECTED.csv LEADERS
Uses the files fetch_probe.py downloaded to kaggle_out/<DEST_NAME> and checks:
  - the CSV is a valid submission (columns, 400 unique ids of the sample, no empty list, <= 25 candidates);
  - the cell ran and applied (mist_vote_report.json: applied, no errors, nothing skipped for time);
  - the input of the cell is byte-for-byte the control's final list in every row (the cell is the only difference);
  - no candidate set changed;
  - the output equals, row by row, what the same cell produced on the pod for the same lists (EXPECTED.csv) and the
    number of leaders moved is LEADERS.
Appends its verdict to experiments/mist_ft_20261123/results/PROBES_VALIDATED.json only when every check passes.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SUB = HERE.parent
ROOT = SUB.parents[1]
OUT = ROOT / 'experiments' / 'mist_ft_20261123' / 'results' / 'PROBES_VALIDATED.json'


def main():
    slug, name, expected, leaders = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
    d = SUB / 'kaggle_out' / name
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    s, pre, ctl, exp = rd(d / 'submission.csv'), rd(d / 'submission_pre_mist.csv'), rd(SUB / 'kaggle_out' / 'c_base_0501_v1' / 'submission.csv'), rd(expected)
    sample = rd(ROOT / 'data' / 'sample_submission.csv')
    rep = json.loads((d / 'mist_vote_report.json').read_text(encoding='utf-8'))
    n = s.smiles.str.split(';').str.len()
    m = s.merge(ctl, on='molecule_id', suffixes=('', '_ctl')).merge(pre, on='molecule_id', suffixes=('', '_pre')).merge(exp, on='molecule_id', suffixes=('', '_exp'))
    lead = lambda c: c.str.split(';').str[0]
    checks = {
        'columns': list(s.columns) == ['molecule_id', 'smiles'],
        'rows_400_unique': len(s) == 400 and s.molecule_id.nunique() == 400,
        'ids_equal_sample': set(s.molecule_id) == set(sample.molecule_id),
        'no_empty_list': int((s.smiles == '').sum()) == 0,
        'at_most_25': int(n.max()) <= 25,
        'cell_applied': rep.get('applied') is True and 'error' not in rep,
        'cell_no_errors': rep.get('errors') == 0 and rep.get('skipped_for_time') == 0,
        'all_rows_merged': len(m) == 400,
        'input_is_control_final': bool((m.smiles_pre == m.smiles_ctl).all()),
        'candidate_sets_unchanged': bool((m.smiles.map(lambda x: sorted(x.split(';'))) == m.smiles_ctl.map(lambda x: sorted(x.split(';')))).all()),
        'equals_pod_expectation': bool((m.smiles == m.smiles_exp).all()),
        'leaders_moved_as_expected': int((lead(m.smiles) != lead(m.smiles_ctl)).sum()) == leaders == rep.get('leaders_changed'),
        'protection_active': rep.get('protect') in ('Q1', 'Q2') and rep.get('stage_file_found') is True,
    }
    info = dict(slug=slug, checks=checks, report=rep, rows_differing_from_pod=int((m.smiles != m.smiles_exp).sum()), leaders_moved=int((lead(m.smiles) != lead(m.smiles_ctl)).sum()),
                lists_changed=int((m.smiles != m.smiles_ctl).sum()), csv_sha256=hashlib.sha256((d / 'submission.csv').read_bytes()).hexdigest())
    print(json.dumps(info, indent=1))
    if not all(checks.values()):
        print('VALIDATION FAILED:', [k for k, v in checks.items() if not v])
        sys.exit(1)
    cur = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {'notes': {}, 'details': {}}
    cur['notes'][slug.split('/')[-1]] = (f"smoke run v1: cell applied on {rep.get('device')} in {rep.get('seconds')} s, {rep.get('lists_scored')} of 12 real lists scored, "
                                         f"{info['leaders_moved']} leaders moved, {info['lists_changed']} lists re-ordered, candidate sets equal to control c_base_0501_v1, input of the cell "
                                         f"identical to the control's final list, output identical row by row to the same cell run on the pod; csv sha256 {info['csv_sha256'][:16]}; "
                                         f"protection {rep.get('protect')}, {rep.get('leaders_protected')} leaders kept, stage file found {rep.get('stage_file_found')}; "
                                         f"Codex panel R10b (1312 real lists of base 0.501, same cell end to end): +0.0184 [+0.0111,+0.0259], leaders 810 -> 835; "
                                         f"natural products there (222): -0.0046 [-0.0173,+0.0077]")
    cur['details'][slug.split('/')[-1]] = info
    OUT.write_text(json.dumps(cur, indent=1, ensure_ascii=False), encoding='utf-8')
    print('VALIDATION PASSED ->', OUT)


if __name__ == '__main__':
    main()

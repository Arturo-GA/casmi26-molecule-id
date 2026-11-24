"""GEN-INSERT: validate the Kaggle smoke run of a probe notebook before it may be submitted.

    .venv/Scripts/python.exe -I -X utf8 submissions/hr_exactmass_0495/gen/validate_gen_probe.py SLUG DEST_NAME KERNEL_DIR [CONTROL_NAME|none]
CONTROL_NAME = folder of kaggle_out with the smoke output of the same base without the cell (default c_base_0501_v1);
'none' when the base has no control run of ours (a public notebook copied unchanged): that comparison is skipped.
With GEN_STRATUM = 'restpos' the commit run does not enforce the group (every list is processed, so the plumbing is
exercised) but it must have found the files that define it, because the scoring run touches nothing without them.
Uses the files fetch_probe.py downloaded to kaggle_out/<DEST_NAME> and the BUILD.json of the notebook folder, and checks:
  - the CSV is a valid submission (columns, 400 unique ids of the sample, no empty list, <= 25 candidates, no repeats);
  - the cell ran and applied (gen_insert_report.json: applied, no error, at least one GPU, every worker ended with
    code 0, no row errors, every row generated);
  - the input of the cell is byte-for-byte the control's final list in every row (the cell is the only difference);
  - no leader changed, and every changed list is the old list with ONE new structure at rank 2 whose first InChIKey
    block was not in the list (the last entry dropped when the list was full);
  - replaying the cell's own merge function (taken from gen_cell.py, parameters from BUILD.json) on the cell's input
    and on the generator output the notebook saved gives the notebook's submission.csv row by row.
The sampling itself is stochastic, so there is no pod expectation to compare with: the replay checks the rule, the
other checks the mechanics. Prints the projected generation time for the hidden test (400 molecules).
Appends its verdict to experiments/gen_insert_20261123/results/PROBES_VALIDATED.json only when every check passes.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
SUB = HERE.parent
ROOT = SUB.parents[1]
OUT = ROOT / 'experiments' / 'gen_insert_20261123' / 'results' / 'PROBES_VALIDATED.json'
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
    slug, name, kdir = sys.argv[1], sys.argv[2], SUB / sys.argv[3]
    control = sys.argv[4] if len(sys.argv) > 4 else 'c_base_0501_v1'
    d = SUB / 'kaggle_out' / name
    build = json.loads((kdir / 'BUILD.json').read_text(encoding='utf-8'))
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    s, pre = rd(d / 'submission.csv'), rd(d / 'submission_pre_gen.csv')
    ctl = rd(SUB / 'kaggle_out' / control / 'submission.csv') if control != 'none' else pre.copy()
    sample = rd(ROOT / 'data' / 'sample_submission.csv')
    rep = json.loads((d / 'gen_insert_report.json').read_text(encoding='utf-8'))
    gen = {}
    for l in (d / 'gen_insert_out.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(l)
        gen[r['molecule_id']] = r
    src = (SUB / 'gen_cell.py').read_text(encoding='utf-8')
    ns = {}
    exec(re.search(r'def _gen_merge\(.*?\n\n\n', src, re.S).group(0), ns)
    merge = ns['_gen_merge']
    assert build.get('gen_margin') is None, 'the replay does not cover the margin gate'
    n = s.smiles.str.split(';').str.len()
    m = s.merge(ctl, on='molecule_id', suffixes=('', '_ctl')).merge(pre, on='molecule_id', suffixes=('', '_pre'))
    replay_same, one_new, new_absent, inserted, promoted = 0, True, True, 0, 0
    for r in m.itertuples(index=False):
        old, new = r.smiles_pre.split(';'), r.smiles.split(';')
        g = gen.get(r.molecule_id)
        exp = old
        if g and g.get('preds') and len(old) >= 2:
            exp, act = merge(old, [key(x) for x in old], g['preds'], build['gen'], build['gen_order'], build['gen_promote'], build['gen_max_heavy'], heavy)
            inserted += act == 'inserted'
            promoted += act == 'promoted'
        replay_same += exp == new
        if new != old:
            added = [x for x in new if x not in old]
            if build['gen_promote'] and not added:
                continue
            one_new &= len(added) == 1 and new[1] == added[0] and new[0] == old[0] and [x for x in new if x != added[0]] == old[:len(new) - 1]
            new_absent &= bool(added) and key(added[0]) not in {key(x) for x in old}
    exits = [c for wave in rep.get('worker_exit', []) for c in wave.values()]
    checks = {
        'columns': list(s.columns) == ['molecule_id', 'smiles'],
        'rows_400_unique': len(s) == 400 and s.molecule_id.nunique() == 400,
        'ids_equal_sample': set(s.molecule_id) == set(sample.molecule_id),
        'no_empty_list': int((s.smiles == '').sum()) == 0,
        'at_most_25': int(n.max()) <= 25,
        'no_repeated_candidate': bool(s.smiles.map(lambda x: len(x.split(';')) == len(set(x.split(';')))).all()),
        'cell_applied': rep.get('applied') is True and 'error' not in rep,
        'gpu_used': int(rep.get('gpus', 0)) >= 1,
        'workers_ended_clean': bool(exits) and all(c == 0 for c in exits),
        'every_row_generated': rep.get('generated') == rep.get('rows') and rep.get('row_errors') == 0,
        'all_rows_merged': len(m) == 400,
        'input_is_control_final': control == 'none' or bool((m.smiles_pre == m.smiles_ctl).all()),
        'leaders_unchanged': bool((m.smiles.str.split(';').str[0] == m.smiles_pre.str.split(';').str[0]).all()),
        'changed_lists_have_one_new_entry_at_rank_2': bool(one_new),
        'new_entries_were_not_in_the_list': bool(new_absent),
        'replay_of_the_merge_equals_output': replay_same == len(m),
        'counts_match_report': inserted == rep.get('inserted') and promoted == rep.get('promoted'),
    }
    if build.get('gen_stratum') == 'restpos':
        si = rep.get('stratum_info') or {}
        checks['stratum_files_found'] = bool(si.get('evidence') and si.get('pre_extlib'))
        checks['stratum_not_enforced_in_commit'] = rep.get('stratum_enforced') is False
        checks['tier_ran_before_the_cell'] = bool(si.get('before_vt'))
    per_row, gpus = rep.get('row_seconds_median') or 0.0, max(int(rep.get('gpus', 1)), 1)
    info = dict(slug=slug, control=control, checks=checks, report={k: v for k, v in rep.items() if k != 'worker_log_tail'}, lists_changed=int((m.smiles != m.smiles_pre).sum()),
                inserted=int(inserted), promoted=int(promoted), projected_hidden_generation_minutes=round(400 * per_row / gpus / 60, 1),
                csv_sha256=hashlib.sha256((d / 'submission.csv').read_bytes()).hexdigest(), build={k: build.get(k) for k in build if k.startswith('gen')})
    print(json.dumps(info, indent=1))
    if not all(checks.values()):
        print('VALIDATION FAILED:', [k for k, v in checks.items() if not v])
        sys.exit(1)
    cur = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {'notes': {}, 'details': {}}
    cur['notes'][slug.split('/')[-1]] = (f"smoke run: generation cell applied with {rep.get('gpus')} GPU(s), {rep.get('generated')} of {rep.get('rows')} molecules generated "
                                         f"(median {per_row} s per molecule; projected {info['projected_hidden_generation_minutes']} min for 400), {inserted} structures inserted at rank 2, "
                                         f"{promoted} moved up; leaders unchanged; stratum files {rep.get('stratum_info')}; the merge replayed offline from the saved "
                                         f"generator output gives the notebook's CSV row by row; csv sha256 {info['csv_sha256'][:16]}")
    cur['details'][slug.split('/')[-1]] = info
    OUT.write_text(json.dumps(cur, indent=1, ensure_ascii=False), encoding='utf-8')
    print('VALIDATION PASSED ->', OUT)


if __name__ == '__main__':
    main()

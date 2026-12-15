"""Pairwise comparison of two runs of the isolayer runner (sigbench_20261202, Enmienda 21; 3-dic-2026).

A run folder holds what isolayer_run.py writes next to its audit: isolayer_audit.json, isolayer_engine_features.parquet,
isolayer_dump.parquet, submission_isolayer.csv and submission_pre_isolayer.csv (the Kaggle smoke folder
data/smoke_full_v1 or a pod run folder downloaded from Runpod). Compares:
  * the audit counts (groups, members, matched, formula agreement, layer report) and the engine receipt;
  * the engine features per (molecule, pid): candidate sets, NaN pattern, max |diff| and max relative diff per column;
  * every signal and the IR2L score per group member (molecule, slot);
  * the final lists: how many differ, in how many slots, and whether the top 1 changed.
Report: experiments/sigbench_20261202/results/runpod_gpu/<name>.json
Run: .venv\\Scripts\\python.exe -B experiments\\sigbench_20261202\\runpod_gpu\\compare_gpu.py A_DIR B_DIR --name NAME [--tol 1e-5] [--common]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
EXP = Path(__file__).resolve().parents[1]


def lists_of(csv):
    s = pd.read_csv(csv, dtype=str, keep_default_na=False)
    return {str(m): [x for x in re.split('[; ]', v) if x] for m, v in zip(s.molecule_id, s.smiles)}


def col_diffs(M, cols, sa, sb):
    out = {}
    for c in cols:
        x = pd.to_numeric(M[c + sa], errors='coerce').to_numpy(np.float64)
        y = pd.to_numeric(M[c + sb], errors='coerce').to_numpy(np.float64)
        fx, fy = np.isfinite(x), np.isfinite(y)
        both = fx & fy
        d = np.abs(x[both] - y[both])
        scale = np.maximum(np.abs(x[both]), np.abs(y[both]))
        rel = d / np.where(scale > 0, scale, 1.0)
        out[c] = dict(nan_mismatch=int((fx != fy).sum()), finite=int(both.sum()),
                      max_abs=float(d.max()) if both.any() else None,
                      max_rel=float(rel.max()) if both.any() else None,
                      n_diff=int((d > 0).sum()), n_rel_gt_1e4=int((rel > 1e-4).sum()), n_rel_gt_1e3=int((rel > 1e-3).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--name', required=True)
    ap.add_argument('--tol', type=float, default=1e-5, help='max |diff| allowed in the engine features for MATCH')
    ap.add_argument('--common', action='store_true', help='compare only the molecules present in both runs')
    a = ap.parse_args()
    A, B = Path(a.a).resolve(), Path(a.b).resolve()
    rep = dict(a=str(A), b=str(B), tol=a.tol)
    aud = {k: json.loads((P / 'isolayer_audit.json').read_text(encoding='utf-8')) for k, P in (('a', A), ('b', B))}
    rep['status_runs'] = {k: v.get('status') for k, v in aud.items()}
    rep['engine'] = {k: v.get('engine') for k, v in aud.items()}
    rep['audit_compare'] = {k: dict(a=aud['a'].get(k), b=aud['b'].get(k), equal=aud['a'].get(k) == aud['b'].get(k))
                            for k in ('molecules_with_groups', 'group_members', 'matched', 'formula_agree', 'layer')}
    pre_a, pre_b = lists_of(A / 'submission_pre_isolayer.csv'), lists_of(B / 'submission_pre_isolayer.csv')
    rep['same_input_lists'] = pre_a == pre_b
    common = set(pre_a) & set(pre_b) if a.common else None
    if common is not None:              # audit counts are per run and are not comparable in this mode
        rep['common_molecules'] = len(common)
        rep['same_input_lists'] = all(pre_a[m] == pre_b[m] for m in common)
    # engine features
    FA, FB = pd.read_parquet(A / 'isolayer_engine_features.parquet'), pd.read_parquet(B / 'isolayer_engine_features.parquet')
    for D in (FA, FB):
        D['mid'] = D.mid.astype(str)
        D['pid'] = D.pid.astype(np.int64)
    if common is not None:
        FA, FB = FA[FA.mid.isin(common)], FB[FB.mid.isin(common)]
    J = FA.merge(FB, on=['mid', 'pid'], how='outer', suffixes=('_a', '_b'), indicator=True)
    num = [c for c in FA.columns if c not in ('mid', 'pid') and c in FB.columns
           and pd.api.types.is_numeric_dtype(FA[c]) and pd.api.types.is_numeric_dtype(FB[c])]
    both = J[J['_merge'] == 'both']
    d = col_diffs(both, num, '_a', '_b')
    key_equal = bool((both['key_a'] == both['key_b']).all())
    worst = sorted(((v['max_abs'] or 0.0, c) for c, v in d.items()), reverse=True)[:15]
    rep['engine_features'] = dict(molecules_a=int(FA.mid.nunique()), molecules_b=int(FB.mid.nunique()),
                                  rows_a=int(len(FA)), rows_b=int(len(FB)), rows_both=int(len(both)),
                                  rows_only_a=int((J['_merge'] == 'left_only').sum()),
                                  rows_only_b=int((J['_merge'] == 'right_only').sum()), key_equal_on_common=key_equal,
                                  compared=len(num),
                                  bit_identical=int(sum(v['n_diff'] == 0 and v['nan_mismatch'] == 0 for v in d.values())),
                                  max_abs_all=max((v['max_abs'] or 0.0) for v in d.values()) if d else None,
                                  nan_mismatch_all=int(sum(v['nan_mismatch'] for v in d.values())),
                                  features_rel_gt_1e4=[c for c, v in d.items() if v['n_rel_gt_1e4']],
                                  features_rel_gt_1e3=[c for c, v in d.items() if v['n_rel_gt_1e3']],
                                  worst=[dict(feature=c, max_abs=m, max_rel=d[c]['max_rel'], n_diff=d[c]['n_diff'],
                                              n_rel_gt_1e3=d[c]['n_rel_gt_1e3'], nan_mismatch=d[c]['nan_mismatch'])
                                         for m, c in worst],
                                  per_feature=d)
    # group members: signals and IR2L (the notebook cell runs the runner without --dump: then this part is skipped)
    if (A / 'isolayer_dump.parquet').is_file() and (B / 'isolayer_dump.parquet').is_file():
        DA, DB = pd.read_parquet(A / 'isolayer_dump.parquet'), pd.read_parquet(B / 'isolayer_dump.parquet')
        for D in (DA, DB):
            D['mid'] = D.mid.astype(str)
            D['i'] = D.i.astype(int)
        if common is not None:
            DA, DB = DA[DA.mid.isin(common)], DB[DB.mid.isin(common)]
        M = DA.merge(DB, on=['mid', 'i'], how='outer', suffixes=('_a', '_b'), indicator=True)
        cols = [c for c in DA.columns if c not in ('mid', 'i', 'key', 'formula_final') and c in DB.columns]
        md = col_diffs(M[M['_merge'] == 'both'], cols, '_a', '_b')
        rep['member_rows'] = dict(a=int(len(DA)), b=int(len(DB)), both=int((M['_merge'] == 'both').sum()))
        rep['member_diffs'] = md
    else:
        rep['member_rows'] = rep['member_diffs'] = 'skipped: no isolayer_dump.parquet in one of the runs'
    # final lists
    la, lb = lists_of(A / 'submission_isolayer.csv'), lists_of(B / 'submission_isolayer.csv')
    diff = []
    for m in la:
        if common is not None and m not in common:
            continue
        x, y = la[m], lb.get(m, [])
        if x != y:
            diff.append(dict(mid=m, slots_changed=int(sum(p != q for p, q in zip(x, y)) + abs(len(x) - len(y))),
                             top1_changed=bool(x[:1] != y[:1]), same_set=sorted(x) == sorted(y)))
    rep['lists'] = dict(molecules=len(la) if common is None else len(common), different=len(diff), top1_changed=int(sum(r['top1_changed'] for r in diff)),
                        slots_changed=int(sum(r['slots_changed'] for r in diff)), details=diff[:40])
    eng_ok = (rep['engine_features']['rows_only_a'] == 0 and rep['engine_features']['rows_only_b'] == 0 and key_equal
              and rep['engine_features']['nan_mismatch_all'] == 0
              and (rep['engine_features']['max_abs_all'] or 0.0) <= a.tol)
    audit_ok = common is not None or all(rep['audit_compare'][k]['equal'] for k in ('molecules_with_groups', 'group_members', 'matched',
                                                               'formula_agree'))
    rep['status'] = ('MATCH' if eng_ok and audit_ok and not diff else
                     'MATCH_FEATURES_LISTS_DIFFER' if eng_ok and audit_ok else 'DIFFERENCES')
    out = EXP / 'results' / 'runpod_gpu' / f'{a.name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    show = {k: rep[k] for k in ('status_runs', 'engine', 'same_input_lists', 'member_rows', 'lists')}
    show['audit_equal'] = {k: v['equal'] for k, v in rep['audit_compare'].items()}
    show['engine_features'] = {k: v for k, v in rep['engine_features'].items() if k not in ('per_feature',)}
    md = rep['member_diffs'] if isinstance(rep['member_diffs'], dict) else {}
    show['member_max_abs'] = {c: v['max_abs'] for c, v in md.items()} or rep['member_diffs']
    show['member_nan_mismatch'] = int(sum(v['nan_mismatch'] for v in md.values()))
    show['lists'] = {k: v for k, v in rep['lists'].items() if k != 'details'}
    print(json.dumps(show, indent=1, default=str))
    print(rep['status'], '->', out)


if __name__ == '__main__':
    main()

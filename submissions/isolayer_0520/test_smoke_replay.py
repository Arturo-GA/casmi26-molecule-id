"""Local replay of a Kaggle smoke run of the isolayer runner (isolayer_0520, 3-dic-2026).

Takes the outputs of jarturo/casmi26-isolayer-full-smoke (downloaded with --file-pattern into a fresh folder) and
re-runs on this laptop everything after the engine: isolayer_run.py with --features-from the engine features computed
on Kaggle, the same submission lists, the visible test.parquet, the local dataset folder (state files gzipped, as
written; on Kaggle they arrive decompressed) and a work dir with hard links to the bench spectrum cache and train
structures (train_structs.parquet is byte-identical to the pool's, see test_deploy_signals.py). Compares with Kaggle:
  * audit counts (group members, matched, formula agreement, layer report);
  * every signal and the IR2L score of every group member (NaN pattern and max |diff|);
  * the final lists (exact equality).
With --engine-smoke DIR it also compares the engine features of the full smoke (pinned image of the 0.520 notebook)
with those of jarturo/casmi26-isolayer-engine-smoke (latest image) on the common (molecule, key) rows.
Report: experiments/sigbench_20261202/results/smoke_replay/<folder name>.json
Run: .venv\\Scripts\\python.exe -B submissions\\isolayer_0520\\test_smoke_replay.py DIR [--engine-smoke DIR2]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments' / 'sigbench_20261202'
CODE = EXP / 'data' / 'code'
ASSETS = ROOT / 'datasets' / 'casmi26-isolayer'
TOL = 1e-9


def lists_of(csv):
    s = pd.read_csv(csv, dtype=str, keep_default_na=False)
    return dict(zip(s.molecule_id.astype(str), s.smiles))


def col_diffs(M, cols, sa, sb):
    out = {}
    for c in cols:
        x = pd.to_numeric(M[c + sa], errors='coerce').to_numpy(np.float64)
        y = pd.to_numeric(M[c + sb], errors='coerce').to_numpy(np.float64)
        fx, fy = np.isfinite(x), np.isfinite(y)
        both = fx & fy
        d = np.abs(x[both] - y[both])
        scale = np.maximum(np.abs(x[both]), np.abs(y[both]))
        out[c] = dict(nan_mismatch=int((fx != fy).sum()), finite=int(both.sum()),
                      max_abs=float(d.max()) if both.any() else None,
                      max_rel=float(np.max(d / np.where(scale > 0, scale, 1.0))) if both.any() else None,
                      n_diff=int((d > 0).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kaggle_dir')
    ap.add_argument('--engine-smoke', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--test', default=str(ROOT / 'data' / 'test.parquet'), help='visible test (self-check: fabricated)')
    a = ap.parse_args()
    K = Path(a.kaggle_dir).resolve()          # the runner runs in a temp dir: absolute paths only
    a.test = str(Path(a.test).resolve())
    rep = dict(kaggle_dir=str(K))
    summ = json.loads((K / 'smoke_summary.json').read_text(encoding='utf-8'))
    kaud = json.loads((K / 'isolayer_audit.json').read_text(encoding='utf-8'))
    rep['kaggle'] = {k: summ.get(k) for k in ('returncode', 'runner_s', 'python', 'versions', 'permutation_check',
                                              'lists_changed', 'lists_changed_by_source', 'wall_s')}
    rep['kaggle_audit'] = {k: kaud.get(k) for k in ('status', 'molecules', 'molecules_with_groups', 'group_members',
                                                    'matched', 'formula_agree', 'engine', 'signals', 'layer', 'error',
                                                    'seconds')}
    print('kaggle audit:', json.dumps(rep['kaggle_audit'], default=str)[:1500], flush=True)
    assert kaud.get('status') == 'ok', kaud.get('error')
    tmp = Path(tempfile.mkdtemp(prefix='isolayer_replay_'))
    try:
        work = tmp / 'work'
        work.mkdir()
        for f in ['spec_meta.parquet', 'spec_off.npy', 'spec_mz.npy', 'spec_it.npy']:
            os.link(EXP / 'data' / 'work' / f, work / f)
        os.link(EXP / 'data' / 'aux' / 'train_structs.parquet', work / 'train_structs.parquet')
        cmd = [sys.executable, '-B', str(ASSETS / 'code' / 'isolayer_run.py'),
               '--sub', str(K / 'submission_pre_isolayer.csv'), '--test', a.test,
               '--train', 'unused', '--out', str(tmp / 'out.csv'), '--audit', str(tmp / 'audit.json'),
               '--assets', str(ASSETS), '--work', str(work), '--reuse-work', '',
               '--features-from', str(K / 'isolayer_engine_features.parquet'), '--workers', str(a.workers),
               '--dump', str(tmp / 'dump.parquet')]
        env = dict(os.environ, PYTHONPATH=str(CODE), PYTHONIOENCODING='utf-8')
        r = subprocess.run(cmd, env=env, cwd=str(tmp))
        laud = json.loads((tmp / 'audit.json').read_text(encoding='utf-8'))
        assert r.returncode == 0 and laud.get('status') == 'ok', laud.get('error')
        rep['audit_compare'] = {k: dict(kaggle=kaud.get(k), local=laud.get(k), equal=kaud.get(k) == laud.get(k))
                                for k in ('molecules_with_groups', 'group_members', 'matched', 'formula_agree', 'layer')}
        KD = pd.read_parquet(K / 'isolayer_dump.parquet')
        LD = pd.read_parquet(tmp / 'dump.parquet')
        for D in (KD, LD):
            D['mid'] = D.mid.astype(str)
            D['i'] = D.i.astype(int)
        M = KD.merge(LD, on=['mid', 'i'], how='outer', suffixes=('_k', '_l'), indicator=True)
        rep['dump_rows'] = dict(kaggle=int(len(KD)), local=int(len(LD)), both=int((M['_merge'] == 'both').sum()))
        cols = [c for c in KD.columns if c not in ('mid', 'i', 'key', 'formula_final')]
        rep['member_diffs'] = col_diffs(M, cols, '_k', '_l')
        kl, ll = lists_of(K / 'submission_isolayer.csv'), lists_of(tmp / 'out.csv')
        neq = [m for m in kl if kl[m] != ll.get(m)]
        rep['lists'] = dict(molecules=len(kl), different=len(neq), different_ids=neq[:20])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if a.engine_smoke:
        E = Path(a.engine_smoke).resolve()
        A = pd.read_parquet(K / 'isolayer_engine_features.parquet')
        B = pd.read_parquet(E / 'feats.parquet')
        for D in (A, B):
            D['mid'] = D.mid.astype(str)
        common = sorted(set(A.mid) & set(B.mid))
        A, B = A[A.mid.isin(common)], B[B.mid.isin(common)]
        J = A.merge(B, on=['mid', 'key'], how='outer', suffixes=('_a', '_b'), indicator=True)
        num = [c for c in A.columns if c not in ('mid', 'key') and c in B.columns
               and pd.api.types.is_numeric_dtype(A[c]) and pd.api.types.is_numeric_dtype(B[c])]
        d = col_diffs(J[J['_merge'] == 'both'], num, '_a', '_b')
        worst = sorted(((v['max_abs'] or 0.0, c) for c, v in d.items()), reverse=True)[:12]
        rep['engine_cross_image'] = dict(molecules=len(common), rows_full=int(len(A)), rows_engine_smoke=int(len(B)),
                                         rows_both=int((J['_merge'] == 'both').sum()),
                                         features_compared=len(num),
                                         features_bit_identical=int(sum(v['n_diff'] == 0 and v['nan_mismatch'] == 0
                                                                        for v in d.values())),
                                         worst=[dict(feature=c, max_abs=m, max_rel=d[c]['max_rel'],
                                                     n_diff=d[c]['n_diff'], nan_mismatch=d[c]['nan_mismatch'])
                                                for m, c in worst],
                                         per_feature=d)
    ok = (all(v['equal'] for v in rep['audit_compare'].values()) and rep['lists']['different'] == 0
          and rep['dump_rows']['kaggle'] == rep['dump_rows']['local'] == rep['dump_rows']['both']
          and all(v['nan_mismatch'] == 0 and (v['max_abs'] is None or v['max_abs'] <= TOL)
                  for v in rep['member_diffs'].values()))
    rep['status'] = 'PASS' if ok else 'DIFFERENCES'
    out = EXP / 'results' / 'smoke_replay' / f'{K.name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    show = {k: rep[k] for k in ('audit_compare', 'dump_rows', 'lists') if k in rep}
    show['member_diffs_max_abs'] = {c: v['max_abs'] for c, v in rep['member_diffs'].items()}
    show['member_nan_mismatch'] = sum(v['nan_mismatch'] for v in rep['member_diffs'].values())
    if 'engine_cross_image' in rep:
        show['engine_cross_image'] = {k: v for k, v in rep['engine_cross_image'].items() if k != 'per_feature'}
    print(json.dumps(show, indent=1, default=str), flush=True)
    print(rep['status'], '->', out, flush=True)


if __name__ == '__main__':
    main()

"""Ensayo local de la celda HR con los archivos REALES de una corrida de Kaggle de la base (control, modo smoke).

Toma de kaggle_out/<run>/ los archivos que la base deja antes del consenso (frozen_candidate_evidence.parquet,
effective_query_spectra.parquet, neural_public.parquet, neural_ours.parquet y el ensamble
neural_candidate_features.parquet), ejecuta la MISMA celda del notebook generado con los modelos indicados y
comprueba el resultado contra un calculo independiente. Es lo que hara la corrida integrada en esas moleculas.

usage: .cache/casmi-gpu/Scripts/python.exe -I -B submissions/hr_exactmass_0495/test_control_replay.py base_v1 MODEL [MODEL ...]
"""
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / 'experiments/exactmass_prod_20261121'
sys.path.insert(0, str(EXP))
import rankfuse as RF  # noqa: E402


def main():
    run, models = sys.argv[1], sys.argv[2:]
    src = HERE / 'kaggle_out' / run
    nb = json.loads(next((HERE / 'kernel').glob('*.ipynb')).read_text(encoding='utf-8'))
    srcs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells']]
    cell = next(s for s in srcs if 'def hr_member' in s)
    pinned = next(s for s in srcs if "MODULES['ranking.py']" in s)
    tmp = Path(tempfile.mkdtemp(prefix='hr_replay_'))
    root, inp = tmp / 'working', tmp / 'input'
    code = root / 'p2s_code'
    code.mkdir(parents=True)
    (inp / 'hr').mkdir(parents=True)
    for node in ast.parse(pinned).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            name = ast.literal_eval(node.targets[0].slice)
            if name in ('ranking.py', 'consensus.py'):
                (code / name).write_text(ast.literal_eval(node.value), encoding='utf-8')
    for i, m in enumerate(models):
        shutil.copyfile(EXP / 'results' / f'{m}.pt', inp / 'hr' / f'hr_{i}.pt')
        shutil.copyfile(EXP / 'results' / f'{m}.json', inp / 'hr' / f'hr_{i}.json')
    for f in ('neural_candidate_features.parquet', 'neural_public.parquet', 'neural_ours.parquet',
              'frozen_candidate_evidence.parquet', 'effective_query_spectra.parquet'):
        shutil.copyfile(src / f, root / f)
    sys.path.insert(0, str(code))

    def run_stage(args, log, name):
        argv = [os.environ.get('HR_DEVICE', 'cuda') if str(a) == 'cuda' else str(a) for a in args]
        with open(log, 'w') as h:
            subprocess.run(argv[:1] + ['-I', '-B'] + argv[1:], check=True, stdout=h, stderr=subprocess.STDOUT)
        print('STAGE', Path(log).read_text().strip().splitlines()[-1])

    ns = dict(ROOT=root, INPUT=inp, CODE=code, hashlib=hashlib, json=json, shutil=shutil, sys=sys, np=np, pd=pd,
              YELLOW='yellow', RED='red', note=lambda *a: print('NOTE', *a), run_stage=run_stage,
              CUSTOM=dict(w_top=0.25, w_mid=0.75, rescue=0), RRF_OFFSET=3.0)
    exec(compile(cell, 'hr_cell', 'exec'), ns)
    w = dict(ns['NEURAL_WEIGHTS'])
    info = ns['hr_member']()
    assert info['applied'], info
    base = pd.read_parquet(root / 'neural_base_ensemble.parquet')
    new = pd.read_parquet(root / 'neural_candidate_features.parquet')
    pub = pd.read_parquet(root / 'neural_public.parquet')
    ours = pd.read_parquet(root / 'neural_ours.parquet')
    hr = pd.read_parquet(root / 'hr_candidate_scores.parquet')
    key = ['molecule_id', 'smiles']
    m = new[key + ['baseline_rank', 'processed', 'neural_ok', 'neural_score']].merge(
        base[key + ['neural_score']].rename(columns={'neural_score': 'base'}), on=key).merge(
        pub[key + ['neural_score']].rename(columns={'neural_score': 'pub'}), on=key).merge(
        ours[key + ['neural_score']].rename(columns={'neural_score': 'ours'}), on=key).merge(hr, on=key)
    assert len(m) == len(new)
    rows, worst = [], 0.0
    for mid, g in m.groupby('molecule_id', sort=False):
        g = g.sort_values('baseline_rank', kind='stable')
        if not g.hr_ok.all():
            assert np.allclose(g.neural_score.values, g.base.values, equal_nan=True)     # untouched molecules
            continue
        h = g.hr_score.values.astype(float)
        h = np.where(np.isfinite(h), h, np.nanmean(h))
        exp = (w['public'] * RF.zscore(g['pub'].fillna(0).values) + w['ours'] * RF.zscore(g['ours'].fillna(0).values)
               + w['hr'] * RF.zscore(h)) / (w['public'] + w['ours'] + w['hr'])
        worst = max(worst, float(np.abs(exp - g.neural_score.values).max()))
        a = list(RF.leader_safe_order(g.base.values))
        b = list(RF.leader_safe_order(g.neural_score.values))
        moved = sum(int(x != y) for x, y in zip(a, b))
        rows.append(dict(molecule_id=mid, n=len(g), leader_changed=bool(a[0] != b[0]), positions_changed=int(moved),
                         rank2_changed=bool(len(a) > 1 and a[1] != b[1]),
                         corr_base_new=float(np.corrcoef(g.base.values, g.neural_score.values)[0, 1])))
    d = pd.DataFrame(rows)
    assert worst < 1e-6, worst
    print('PASS neural_score == weighted mean of z(public), z(ours), z(HR) on', len(d), 'molecules; max abs diff', worst)
    print('report:', json.dumps(info))
    print(d.to_string(index=False))
    print('molecules:', len(d), '| leader changed:', int(d.leader_changed.sum()), '| rank 2 changed:', int(d.rank2_changed.sum()),
          '| mean positions changed:', round(float(d.positions_changed.mean()), 1), 'of', int(d.n.median()))
    (EXP / 'results' / f'replay_{run}.json').write_text(json.dumps(dict(report=info, per_molecule=rows), indent=1), encoding='utf-8')
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()

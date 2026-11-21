"""Prueba local de la celda HR del notebook con las exportaciones de R10 (tuberia publica real, 512 moleculas).

Simula el entorno de la celda de ejecucion: ROOT con neural_candidate_features.parquet (ensamble de la base),
neural_public.parquet, frozen_candidate_evidence.parquet y effective_query_spectra.parquet; INPUT con los pesos;
CODE con los modulos fijados de la base (extraidos con ast.literal_eval, sin ejecutar el notebook). Ejecuta la
MISMA cadena de celda que va al notebook generado y comprueba:
  1. peso 0  -> neural_candidate_features.parquet queda identico byte a byte;
  2. peso >0 -> informe aplicado, mismas filas y columnas, puntajes finitos, y neural_score igual al calculo
     independiente (z(publico) + w z(HR)) / (1 + w) a partir de la salida de hr_stage;
  3. el orden del consenso coincide con la implementacion local (rankfuse) y con p3_r10.

usage: .cache\\casmi-gpu\\Scripts\\python.exe -I -B submissions\\hr_exactmass_0495\\test_local.py MODEL [MODEL ...]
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
R10 = REPO / 'experiments/r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(EXP))
import rankfuse as RF  # noqa: E402


def main():
    models = sys.argv[1:]
    assert models, 'falta el nombre de al menos un modelo guardado en experiments/exactmass_prod_20261121/results'
    nb = json.loads(next((HERE / 'kernel').glob('*.ipynb')).read_text(encoding='utf-8'))
    srcs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells']]
    cell = next(s for s in srcs if 'def hr_member' in s)
    pinned = next(s for s in srcs if "MODULES['ranking.py']" in s)
    tmp = Path(tempfile.mkdtemp(prefix='hr_cell_test_'))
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
    feats = root / 'neural_candidate_features.parquet'
    shutil.copyfile(R10 / 'output' / 'neural_candidate_features.parquet', feats)
    shutil.copyfile(feats, root / 'neural_public.parquet')
    shutil.copyfile(feats, root / 'frozen_candidate_evidence.parquet')
    shutil.copyfile(R10 / 'cache' / 'pre_full_msg_queries.parquet', root / 'effective_query_spectra.parquet')
    sys.path.insert(0, str(code))

    def run_stage(args, log, name):
        print('STAGE', name, flush=True)
        with open(log, 'w') as h:
            argv = [os.environ.get('HR_DEVICE', 'cuda') if str(a) == 'cuda' else str(a) for a in args]
            subprocess.run(argv[:1] + ['-I', '-B'] + argv[1:], check=True, stdout=h, stderr=subprocess.STDOUT)
        print('   ', Path(log).read_text().strip().splitlines()[-1])

    ns = dict(ROOT=root, INPUT=inp, CODE=code, hashlib=hashlib, json=json, shutil=shutil, sys=sys, np=np, pd=pd,
              YELLOW='yellow', RED='red', note=lambda *a: print('NOTE', *a), run_stage=run_stage,
              CUSTOM=dict(w_top=0.25, w_mid=0.75, rescue=0), RRF_OFFSET=3.0)
    exec(compile(cell, 'hr_cell', 'exec'), ns)
    before = feats.read_bytes()
    # 1. weight 0 leaves the file untouched
    ns['NEURAL_WEIGHTS']['hr'] = 0.0
    info0 = ns['hr_member']()
    assert not info0['applied'] and feats.read_bytes() == before
    print('1. PASS peso 0: archivo identico byte a byte')
    # 2. weight w: independent recomputation
    w = 1.0
    ns['NEURAL_WEIGHTS'].update(public=1.0, ours=1.0, hr=w)
    info = ns['hr_member']()
    assert info['applied'] and info['members'] == ['hr', 'public'], info
    old, new = pd.read_parquet(root / 'neural_base_ensemble.parquet'), pd.read_parquet(feats)
    assert list(old.columns) == list(new.columns) and len(old) == len(new)
    assert (old.drop(columns='neural_score').equals(new.drop(columns='neural_score')))
    hr = pd.read_parquet(root / 'hr_candidate_scores.parquet')
    assert (hr.molecule_id.values == old.molecule_id.values).all() and (hr.smiles.values == old.smiles.values).all()
    exp_score = np.zeros(len(old))
    agree = n = 0
    for mid, idx in old.groupby('molecule_id', sort=False).indices.items():
        zk = RF.zscore(old.neural_score.values[idx])
        h = hr.hr_score.values[idx].astype(float)
        h = np.where(np.isfinite(h), h, np.nanmean(h))
        exp_score[idx] = (zk + w * RF.zscore(h)) / (1 + w)
        g = new.iloc[idx].sort_values('baseline_rank', kind='stable')
        import consensus
        a = list(consensus.leader_safe_order(g.neural_score.values, 0.25, 0.75, 3.0))
        b = list(RF.leader_safe_order(exp_score[idx][np.argsort(new.baseline_rank.values[idx], kind='stable')]))
        agree += a == b
        n += 1
    assert np.isfinite(new.neural_score).all()
    assert np.allclose(new.neural_score.values, exp_score, atol=1e-6), float(np.abs(new.neural_score.values - exp_score).max())
    print(f'2. PASS peso {w}: neural_score == (z(publico) + w z(HR)) / (1 + w) en {len(new)} filas; informe', json.dumps(info))
    assert agree == n
    print(f'3. PASS orden del consenso identico en {n} moleculas (modulo fijado de la base vs rankfuse)')
    print('   salida de la etapa:', (root / 'hr_candidate_scores.parquet.info.json').read_text().replace('\n', ' '))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()

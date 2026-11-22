"""Ensayo local de la celda EPRIOR con los archivos REALES de una corrida de Kaggle (modo smoke): ejecuta la misma
celda del notebook generado sobre submission.csv y effective_query_spectra.parquet de esa corrida y comprueba que
solo cambian las moleculas procesadas, que los lideres y los conjuntos de candidatas se conservan, y que con un
fallo provocado la lista queda intacta (falla cerrado).

usage: .cache/casmi-gpu/Scripts/python.exe -I -B submissions/hr_exactmass_0495/test_eprior_cell.py <run> <kernel_dir>
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / 'experiments/eprior_20261122'


def main():
    run, kdir = sys.argv[1], sys.argv[2]
    src = HERE / 'kaggle_out' / run
    nb = json.loads(next((HERE / kdir).glob('*.ipynb')).read_text(encoding='utf-8'))
    srcs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells']]
    cell = next(s for s in srcs if 'def eprior_layer' in s)
    cell = cell.replace('EPRIOR_INFO = eprior_layer()', '')
    tmp = Path(tempfile.mkdtemp(prefix='eprior_cell_'))
    root, inp = tmp / 'working', tmp / 'input'
    code = root / 'p2s_code'
    code.mkdir(parents=True)
    (inp / 'ds').mkdir(parents=True)
    for f in [q.name for q in (EXP / 'results').glob('eprior*.pt')] + ['eprior.json']:
        shutil.copyfile(EXP / 'results' / f, inp / 'ds' / f)
    # an older single-model copy in another dataset that sorts FIRST by path: the cell must still pick the ensemble
    (inp / 'a_old').mkdir()
    shutil.copyfile(EXP / 'results' / 'eprior.pt', inp / 'a_old' / 'eprior.pt')
    old_cfg = json.loads((EXP / 'results' / 'eprior.json').read_text(encoding='utf-8'))
    n_members = len(old_cfg.pop('members', ['eprior.pt']))
    (inp / 'a_old' / 'eprior.json').write_text(json.dumps(old_cfg), encoding='utf-8')
    for f in ('submission.csv', 'effective_query_spectra.parquet', 'frozen_candidate_evidence.parquet'):
        shutil.copyfile(src / f, root / f)
    if (src / 'hr_candidate_scores.parquet').is_file():          # lets the optional leader challenge run
        shutil.copyfile(src / 'hr_candidate_scores.parquet', root / 'hr_candidate_scores.parquet')

    def run_stage(args, log, name):
        argv = ['cpu' if str(a) == 'cuda' else str(a) for a in args]
        with open(log, 'w') as h:
            subprocess.run(argv[:1] + ['-I', '-B'] + argv[1:], check=True, stdout=h, stderr=subprocess.STDOUT)
        print('STAGE', Path(log).read_text().strip().splitlines()[-1])

    ns = dict(ROOT=root, INPUT=inp, CODE=code, hashlib=hashlib, json=json, shutil=shutil, sys=sys, os=os, time=time, np=np, pd=pd,
              run_stage=run_stage, PIPELINE_DONE=True, IS_RERUN=False, COMMIT_MODE='smoke', NB_T0=time.time())
    exec(compile(cell, 'ep_cell', 'exec'), ns)
    before = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    info = ns['eprior_layer']()
    assert info.get('applied'), info
    after = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(root / 'frozen_candidate_evidence.parquet')
    processed = set(ev[ev.processed.astype(bool)].molecule_id.astype(str))
    ch = [m for m, a, b in zip(before.molecule_id, before.smiles, after.smiles) if a != b]
    assert set(ch) <= processed, 'a list of an unprocessed molecule changed'
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(before.smiles, after.smiles))
    assert ns.get('EP_CHALLENGE') or all(a.split(';')[0] == b.split(';')[0] for a, b in zip(before.smiles, after.smiles))
    print(f'1. PASS celda aplicada: {len(ch)} de {len(processed)} listas procesadas cambian; ninguna no procesada; lideres y conjuntos intactos')
    print('   informe:', json.dumps({k: info.get(k) for k in ('active', 'lists_changed', 'rank2_changed', 'leader_changed', 'challenged', 'members', 'challenge', 'seconds')}))
    assert Path(info['model_dir']).name == 'ds' and info.get('members') == n_members, (info.get('model_dir'), info.get('members'))
    print(f"1b. PASS con dos copias adjuntas elige el conjunto mayor ({info['members']} modelos, carpeta {Path(info['model_dir']).name}) aunque la copia antigua va primero por ruta")
    # fail closed: break every model config and run again from the original list
    shutil.copyfile(src / 'submission.csv', root / 'submission.csv')
    (inp / 'ds' / 'eprior.json').write_text('{broken')
    (inp / 'a_old' / 'eprior.json').write_text('{broken')
    info2 = ns['eprior_layer']()
    again = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    assert not info2.get('applied') and again.equals(before), info2
    print('2. PASS falla cerrado: con el modelo roto la lista queda identica;', info2['reason'][:80])
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()

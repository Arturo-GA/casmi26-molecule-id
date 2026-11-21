"""Build the private Kaggle kernels of K1 (one folder per seed). Does NOT push anything.

    .venv\\Scripts\\python.exe experiments\\col_signals_20261120\\kaggle_k1\\build.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BODY = (HERE / 'kernel_body.py').read_text(encoding='utf-8')
RUNS = {1: 'C0,T3,T1,T2,T0', 2: 'C0,T3,T1,T2,T0'}   # most informative arms first, in case the deadline cuts the tail
EPOCHS, STEPS, N_VAL, EVAL_EVERY = 30, 500, 2000, 10
DEADLINE_H = 8.0   # an arm is not started after this many hours (Kaggle session limit is 12 h)

for seed, arms in RUNS.items():
    d = HERE / f'seed{seed}'
    d.mkdir(exist_ok=True)
    head = (f"SEED = {seed}\nARMS = '{arms}'\nEPOCHS = {EPOCHS}\nSTEPS = {STEPS}\nN_VAL = {N_VAL}\n"
            f"EVAL_EVERY = {EVAL_EVERY}\nDEADLINE_H = {DEADLINE_H}\n")
    (d / 'kernel.py').write_text(head + BODY, encoding='utf-8', newline='\n')
    meta = {
        'id': f'jarturo/casmi26-k1-column-signals-s{seed}',
        'title': f'CASMI26 K1 column signals s{seed}',
        'code_file': 'kernel.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ['metric/rdkit-2026-3-3-wheel'],
        'kernel_sources': [],
        'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'],
        'model_sources': [],
    }
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    compile(head + BODY, str(d / 'kernel.py'), 'exec')
    print('built', d)

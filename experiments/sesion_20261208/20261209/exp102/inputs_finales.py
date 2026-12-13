"""EXP102: do A, B, 59704742 (sin VT, 0,483) and C mount the same inputs?

The hypothesis to kill or confirm: a public repo lost 0,012 because its kernel was missing 7 of its
23 inputs and the pipeline simply skipped those stages without erroring. If 59704742 mounted fewer
datasets than B, its -0,049 is a missing-input artefact and says nothing about VT.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
K = {
    'A 59637501 (arm1)': 'exp98/kernels/arm1',
    'B 59681180 (nostrat)': 'exp101/kernels/nostrat',
    '59704742 (sin VT, 0,483)': 'exp101/kernels/novt_nostrat',
    'C (cartera_c)': 'exp102/kernels/cartera_c',
}

meta = {}
for nombre, rel in K.items():
    p = R / rel / 'kernel-metadata.json'
    if not p.is_file():
        print(f'{nombre}: NO HAY {rel}/kernel-metadata.json')
        continue
    meta[nombre] = json.loads(p.read_text(encoding='utf-8'))

for campo in ('dataset_sources', 'kernel_sources', 'competition_sources', 'model_sources'):
    print(f'\n=== {campo} ===')
    conj = {n: set(m.get(campo) or []) for n, m in meta.items()}
    for n, s in conj.items():
        print(f'  {n:26s} {len(s)}')
    base = conj.get('B 59681180 (nostrat)', set())
    for n, s in conj.items():
        if n == 'B 59681180 (nostrat)':
            continue
        falta, sobra = sorted(base - s), sorted(s - base)
        print(f'  -- {n} frente a B: faltan {len(falta)}, sobran {len(sobra)}')
        for x in falta:
            print(f'       FALTA  {x}')
        for x in sobra:
            print(f'       SOBRA  {x}')

print('\n=== resto de los metadatos, por si algo mas difiere ===')
claves = sorted({k for m in meta.values() for k in m}
                - {'dataset_sources', 'kernel_sources', 'competition_sources', 'model_sources'})
for k in claves:
    vals = {n: m.get(k) for n, m in meta.items()}
    if len({json.dumps(v, sort_keys=True) for v in vals.values()}) > 1:
        print(f'  {k}:')
        for n, v in vals.items():
            print(f'     {n:26s} {v}')

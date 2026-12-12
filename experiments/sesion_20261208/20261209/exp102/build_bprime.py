"""EXP102: build the push-ready kernel for Codex's B', the fragment variant he recommends first.

What this touches, and what it does not:
  - Codex's notebook is taken as-is. Verified in ver_bprime.py: 44 code cells, of which 41 of the
    first 42 are byte-identical to arm1; cell 37's only difference is STRAT_ON True -> False; cells
    42 (MASS-TOP8) and 43 (the fragment postprocessor) are new. B' and C differ ONLY in cell 43.
  - P-2 is INSERTED immediately before code cell 40, which is where the four asserts live (L6/L8 on
    analog_cands.json, L13/L14 on submission.csv). Measured, not assumed - see ver_celda41.log.
    A repair placed before cell 41 would run too late.
  - P-3 is APPENDED as a new final cell.
  - Nothing inside the packed cell 41 is touched: its assert is a sha256 over its own source.
  - Metadata copied wholesale from mt8-p100, the environment known to install the wheels.

This only BUILDS the folder. It pushes nothing and submits nothing.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = Path(__file__).resolve().parent
SRC = HERE / 'kernels/bprime/casmi26-0529-bprime-codex.ipynb'
DST = HERE / 'kernels/bprime_push'
NAME = 'casmi26-0529-bprime.ipynb'
SLUG = 'jarturo/casmi26-0529-bprime'
ANTES_DE = 40

sys.path.insert(0, str(HERE))
from celda_reparacion import CELDA as P2  # noqa: E402

P3 = (HERE / 'build_cartera_c.py').read_text(encoding='utf-8').split("GUARD = r'''")[1] \
    .split("'''")[0]


def main():
    nb = json.loads(SRC.read_text(encoding='utf-8'))
    idx = [i for i, c in enumerate(nb['cells']) if c.get('cell_type') == 'code']
    n_before = len(nb['cells'])
    if len(idx) <= ANTES_DE:
        raise SystemExit(f'solo hay {len(idx)} celdas de codigo')

    # Sanity check: the cell we insert before must really be the one with the four asserts.
    target = ''.join(nb['cells'][idx[ANTES_DE]]['source'])
    for marca in ('_v66ag_analog.is_file()', '_v66ag_n_analog > 0',
                  'len(_pred_rows) == len(_sample_ids)', "split(';')) <= 25"):
        if marca not in target:
            raise SystemExit(f'la celda {ANTES_DE} no contiene «{marca}»: no inserto nada')
    print(f'celda {ANTES_DE} confirmada: contiene los cuatro asserts')

    def nueva(src):
        return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                'source': src.splitlines(keepends=True)}

    nb['cells'].insert(idx[ANTES_DE], nueva(P2))
    nb['cells'].append(nueva(P3))
    DST.mkdir(parents=True, exist_ok=True)
    (DST / NAME).write_text(json.dumps(nb), encoding='utf-8')
    print(f'notebook: {n_before} -> {len(nb["cells"])} celdas (P-2 antes de la {ANTES_DE}, P-3 al final)')

    ref = json.loads((HERE / 'kernels/mt8p100/kernel-metadata.json').read_text(encoding='utf-8-sig'))
    meta = dict(ref)
    meta['id'] = SLUG
    meta['title'] = 'casmi26-0529-bprime'
    meta['code_file'] = NAME
    meta['is_private'] = True
    meta['enable_internet'] = False
    meta['enable_gpu'] = True
    (DST / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'metadatos: gpu {meta["enable_gpu"]} | internet {meta["enable_internet"]} | '
          f'privado {meta["is_private"]} | {len(meta["dataset_sources"])} datasets')
    print('carpeta:', DST)
    print('\nNO se ha empujado nada. Para empujar: kaggle kernels push -p', DST)


if __name__ == '__main__':
    main()

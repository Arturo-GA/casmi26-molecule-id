"""EXP102: build the push-ready kernel for Codex's variant C.

What this does and does not touch, stated because it matters for the integrity checks:
  - Codex's notebook is taken as-is. Its 42 arm1 cells are byte-identical except cell 37, whose only
    difference is STRAT_ON True -> False, plus two appended cells (MASS-TOP8 and the calibrated
    postprocessor). Verified by sha256 per cell in verif_c.py.
  - P-3 IS applied: one NEW final cell that can never raise and repairs submission.csv (strip, dedup,
    truncate to 25, sample order, fill missing ids, atomic write).
  - P-1 is NOT applied. Cell 41 is a packed cell (lzma+b85) whose assert is a sha256 integrity check
    over its own source; the v66ag asserts live INSIDE that packed source. Rewriting them would make
    the cell's own hash check fail. Refusing to break a sealed integrity guard under time pressure.
  - Metadata copied wholesale from mt8-p100, the environment that is known to install the wheels.
"""
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = Path(__file__).resolve().parent
R = HERE.parent
SRC = R / 'investigacion/codex/laboratorio/final_cartera_calibrada.ipynb'
DST = HERE / 'kernels/cartera_c'
NAME = 'casmi26-0532-cartera-c.ipynb'
SLUG = 'jarturo/casmi26-0532-cartera-c'

GUARD = r'''
# ===== P-3: last-resort repair of submission.csv. Never raises. Changes no ordering. =====
# Runs after everything else. If the file is already well formed this rewrites it unchanged.
try:
    import csv as _fx_csv, os as _fx_os
    from pathlib import Path as _fx_Path
    _fx_work = _fx_Path('/kaggle/working')
    _fx_file = _fx_work / 'submission.csv'
    _fx_comp = _fx_Path(COMP) if 'COMP' in globals() else _fx_Path(
        '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')
    _fx_sample = _fx_comp / 'sample_submission.csv'
    if _fx_file.is_file() and _fx_sample.is_file():
        with _fx_sample.open(encoding='utf8', newline='') as _fh:
            _ids = [r['molecule_id'] for r in _fx_csv.DictReader(_fh)]
        with _fx_file.open(encoding='utf8', newline='') as _fh:
            _rows = {r['molecule_id']: r.get('smiles', '') for r in _fx_csv.DictReader(_fh)}
        _fb = next((str(v).split(';')[0] for v in _rows.values() if str(v).strip()), 'CCO') or 'CCO'
        _out = []
        for _m in _ids:
            _c, _seen = [], set()
            for _s in str(_rows.get(_m, '')).split(';'):
                _s = _s.strip()
                if _s and _s not in _seen:
                    _seen.add(_s)
                    _c.append(_s)
            _out.append((_m, ';'.join((_c or [_fb])[:25])))
        _tmp = _fx_file.with_suffix('.csv.fx')
        with _tmp.open('w', encoding='utf8', newline='') as _fh:
            _w = _fx_csv.writer(_fh)
            _w.writerow(['molecule_id', 'smiles'])
            _w.writerows(_out)
        _fx_os.replace(_tmp, _fx_file)
        _changed = sum(1 for _m, _s in _out if _rows.get(_m) != _s)
        print('[P-3] filas', len(_out), '| reparadas', _changed, flush=True)
    else:
        print('[P-3] no encuentro submission.csv o sample_submission.csv; no toco nada', flush=True)
except Exception:
    import traceback
    traceback.print_exc()
    print('[P-3] la verificacion final fallo; submission.csv se conserva tal cual', flush=True)
'''


def main():
    DST.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC.read_text(encoding='utf-8'))
    n_before = len(nb['cells'])
    nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                        'outputs': [], 'source': GUARD.splitlines(keepends=True)})
    (DST / NAME).write_text(json.dumps(nb), encoding='utf-8')
    print(f'notebook: {n_before} -> {len(nb["cells"])} celdas (solo se anade la celda P-3)')

    ref = json.loads((HERE / 'kernels/mt8p100/kernel-metadata.json').read_text(encoding='utf-8-sig'))
    meta = dict(ref)
    meta['id'] = SLUG
    meta['title'] = 'casmi26-0532-cartera-c'
    meta['code_file'] = NAME
    meta['is_private'] = True
    meta['enable_internet'] = False
    meta['enable_gpu'] = True
    (DST / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'metadatos: gpu {meta["enable_gpu"]} | internet {meta["enable_internet"]} | '
          f'privado {meta["is_private"]} | {len(meta["dataset_sources"])} datasets | '
          f'imagen ...{str(meta.get("docker_image", ""))[-12:]}')
    print('carpeta:', DST)


if __name__ == '__main__':
    main()

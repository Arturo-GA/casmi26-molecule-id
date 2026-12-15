"""Builds the private variant isolayer_0520 of the public 0.520 notebook and its private dataset (3-dic-2026).

    .venv\\Scripts\\python.exe submissions\\isolayer_0520\\build.py            # notebook + dataset folder
Nothing is uploaded. Inputs (read only):
  refs/kozykappa_casmi26-lb-0-520-v66ag-overlay-ice-gl/  public 0.520 notebook (kozykappa, version 6), pinned by
                                                         submissions/v66ag_0520/BASE_SOURCE_SHA256.txt
  submissions/isolayer_0520/isolayer_cell.py             the one new cell, appended after the ICE+GL cell
  datasets/casmi26-isolayer/model/, state/               IR2L models (train_ir2l.py) and signal state
Outputs:
  submissions/isolayer_0520/kernel/                      casmi26-isolayer-0520.ipynb, kernel-metadata.json, BUILD.json
  datasets/casmi26-isolayer/                             code/ (runner + modules), dataset-metadata.json, MANIFEST.json
Every base cell stays byte for byte identical (checked); the only change is the appended cell plus a markdown head.
"""
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'submissions' / 'v66ag_0520'))
import build_variants as BV  # noqa: E402  (read-only helpers: base path, digest, unpack, size limit)

SLUG = 'casmi26-isolayer-0520'
DATASET = ROOT / 'datasets' / 'casmi26-isolayer'
DATASET_ID = 'jarturo/casmi26-isolayer'
CODE_FILES = ['isolayer.py', 'isolayer_run.py', 'engine_features.py', 'deploy_signals.py']
ICEGL_TAIL = "print(f\"[icegl2] {'scoring run' if globals().get('IS_RERUN') else 'commit dry run'} \""
HEAD = ("# Copia privada de «CASMI26 LB 0.520 | v66ag + Overlay + ICE+GL» + capa de isómeros protegida\n\n"
        "Base: notebook público de kozykappa (versión 6, público 0,520), todas las celdas sin cambios, más **una celda nueva** "
        "al final, después de ICE+GL.\n\n"
        "Dentro de cada grupo de igual fórmula del top 25, los miembros con puntaje (salvo un líder de librería con margen "
        "claro) se reordenan en sus mismos puestos por z(1/puesto) + 2·z(IR2L); los que no están en el pool del motor "
        "conservan su puesto. IR2L es un ranker de isómeros LightGBM sobre los 80 rasgos del "
        "motor casmi, fr_pub, NP-likeness y las señales BT, BTML, FR y K01 del estudio privado sigbench_20261202. "
        "Corre en su propio proceso con presupuesto de tiempo; ante cualquier fallo deja `submission.csv` como lo dejó ICE+GL.\n\n"
        "Construido con `submissions/isolayer_0520/build.py`. Crédito del pipeline: los autores que cita la celda siguiente.")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build_dataset():
    missing = [f for f in CODE_FILES if not (HERE / f).is_file()]
    assert not missing, f'missing code files: {missing}'
    for d in ('model', 'state'):
        assert (DATASET / d).is_dir() and any((DATASET / d).iterdir()), f'datasets/casmi26-isolayer/{d}/ is empty'
    code = DATASET / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for cache in [p for p in DATASET.rglob('__pycache__') if p.is_dir()]:   # local bytecode / numba caches: never uploaded
        shutil.rmtree(cache)
    extra = sorted(p.name for p in code.iterdir() if p.name not in CODE_FILES)
    assert not extra, f'unexpected files in {code}: {extra}'
    for f in CODE_FILES:
        src = (HERE / f).read_bytes()
        compile(src, f, 'exec')
        (code / f).write_bytes(src)
    meta = {'title': 'casmi26-isolayer', 'id': DATASET_ID, 'licenses': [{'name': 'CC0-1.0'}],
            'isPrivate': True}
    (DATASET / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    files = sorted(p for p in DATASET.rglob('*') if p.is_file() and p.name not in ('MANIFEST.json',))
    assert not any('__pycache__' in p.parts for p in files)
    man = {str(p.relative_to(DATASET)).replace('\\', '/'): dict(bytes=p.stat().st_size, sha256=sha(p.read_bytes()))
           for p in files}
    (DATASET / 'MANIFEST.json').write_text(json.dumps(man, indent=1), encoding='utf-8')
    total = sum(v['bytes'] for v in man.values())
    print(f'dataset folder {DATASET.relative_to(ROOT)}: {len(man)} files, {total:,} B (not uploaded)')
    return man


def build_notebook():
    raw = BV.BASE_NB.read_bytes()
    nb = json.loads(raw.decode('utf-8'))
    cells = nb['cells']
    digest = BV.source_digest(cells)
    assert BV.BASE_SOURCE_SHA256_FILE.read_text().strip() == digest, 'the base notebook changed: review before rebuilding'
    assert len(cells) == 37 and sum(c['cell_type'] == 'code' for c in cells) == 36, len(cells)
    for c in cells:
        if c['cell_type'] == 'code':
            BV.unpack(BV.src(c))                       # every packed base cell passes its own sha256
    last_txt, _ = BV.effective(BV.src(cells[-1]))
    assert ICEGL_TAIL in last_txt and 'rerank_multi' in last_txt, 'the last base cell is not the ICE+GL fusion'
    base_srcs = [BV.src(c) for c in cells]
    cell_text = (HERE / 'isolayer_cell.py').read_text(encoding='utf-8')
    compile(cell_text, 'isolayer_cell.py', 'exec')
    cid = sha(cell_text.encode('utf-8'))[:8]
    cells.append({'id': cid, 'cell_type': 'code', 'source': cell_text, 'metadata': {'tags': []}, 'outputs': [],
                  'execution_count': None})
    cells.insert(0, {'id': sha(HEAD.encode('utf-8'))[:8], 'cell_type': 'markdown', 'source': HEAD, 'metadata': {'tags': []}})
    assert [BV.src(c) for c in cells[1:-1]] == base_srcs, 'a base cell changed'
    assert len({c.get('id') for c in cells}) == len(cells), 'repeated cell ids'
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    out = HERE / 'kernel'
    out.mkdir(exist_ok=True)
    name = f'{SLUG}.ipynb'
    (out / name).write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')
    pushed = len(json.dumps(nb).encode('utf-8'))
    assert pushed < BV.LIMIT, f'notebook too large to push: {pushed} B >= {BV.LIMIT} B'
    base_meta = json.loads(BV.BASE_META.read_text(encoding='utf-8'))
    ds = list(base_meta['dataset_sources'])
    assert 'dmitriigluzdov/casmi26-fold-safe-fpnet' in ds and 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets' in ds
    ds.append(DATASET_ID)
    meta = {'id': f'jarturo/{SLUG}', 'title': SLUG, 'code_file': name, 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
            'dataset_sources': ds, 'kernel_sources': list(base_meta['kernel_sources']),
            'competition_sources': list(base_meta['competition_sources']), 'model_sources': [],
            'docker_image_pinning_type': 'original', 'docker_image': base_meta['docker_image'],
            'machine_shape': base_meta.get('machine_shape', 'NvidiaTeslaT4')}
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    info = dict(slug=SLUG, built_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                base_notebook=str(BV.BASE_NB.relative_to(ROOT)).replace('\\', '/'), base_file_sha256=sha(raw),
                base_source_sha256=digest, cells=len(cells), new_cell_sha256=sha(cell_text.encode('utf-8')),
                new_cell_position='after the ICE+GL cell (last)', dataset=DATASET_ID,
                disk_bytes=(out / name).stat().st_size, pushed_bytes=pushed, pushed_margin=BV.LIMIT - pushed,
                notebook_sha256=sha((out / name).read_bytes()), pushed_to_kaggle=False)
    (out / 'BUILD.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(f'notebook {out.relative_to(ROOT)}/{name}: {pushed:,} B to push (margin {BV.LIMIT - pushed:,} B); not uploaded')
    return info


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('all', 'notebook'):
        build_notebook()
    if what in ('all', 'dataset'):
        build_dataset()

"""Genera el notebook privado: base publica 0.495 (taeyangg4, fijada por sha256) + el modelo de masa exacta (HR)
como tercer miembro del ensamble de scorers neuronales.

Por que se genera: el notebook publico pesa 900 KB y es de terceros; aqui solo se versionan el parche (hr_cell.py),
las fuentes propias (experiments/exactmass_prod_20261121/hr_model.py y hr_stage.py) y este script. El notebook
generado queda en kernel/ y no se sube a git.

Cambios sobre la base, todos comprobados por asercion:
  1. COMMIT_MODE: 'fast' -> el modo pedido ('smoke' ejecuta 12 moleculas visibles en el commit; el rerun de
     puntuacion ejecuta todo en cualquier modo).
  2. Celda nueva antes de la celda de ejecucion: escribe hr_model.py y hr_stage.py y define hr_member().
  3. Una linea en la celda de ejecucion, despues del ensamble 0.5 z(publico) + 0.5 z(ours): HR_INFO = hr_member().
Con --hr-weight 0 el notebook reproduce la base (control).

usage: .venv\\Scripts\\python.exe -I submissions\\hr_exactmass_0495\\build.py [--hr-weight 1.0] [--commit-mode smoke]
                                                                             [--slug casmi26-hr-exactmass-0495]
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / 'research/review_20261120/public/taeyangg4_casmi26-lb-0-495-network-fr-p5-tail'
NB = SRC / 'casmi26-lb-0-495-network-fr-p5-tail.ipynb'
NB_SHA256 = '__set_by_first_build__'
EXP = ROOT / 'experiments/exactmass_prod_20261121'
HR_DATASET = 'jarturo/casmi26-hr-exactmass'
ANCHOR_RUN = "    BUNDLE = OURS_BUNDLE\n    if not NEURAL_OK:"
ANCHOR_ENS = "print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
ANCHOR_MODE = "COMMIT_MODE = 'fast'"


def src(cell):
    return ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hr-weight', type=float, default=1.0)
    ap.add_argument('--commit-mode', default='smoke', choices=['smoke', 'fast'])
    ap.add_argument('--slug', default='casmi26-hr-exactmass-0495')
    ap.add_argument('--out', default='kernel')
    args = ap.parse_args()
    raw = NB.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    pin = HERE / 'BASE_SHA256.txt'
    if pin.is_file():
        assert pin.read_text().strip() == sha, 'el notebook base cambio: revisar antes de regenerar'
    else:
        pin.write_text(sha + '\n')
    nb = json.loads(raw.decode('utf-8'))
    cells = nb['cells']
    code = [i for i, c in enumerate(cells) if c['cell_type'] == 'code']
    i_mode = [i for i in code if ANCHOR_MODE in src(cells[i])]
    i_run = [i for i in code if ANCHOR_RUN in src(cells[i])]
    assert len(i_mode) == 1 and len(i_run) == 1, (i_mode, i_run)
    i_mode, i_run = i_mode[0], i_run[0]
    # 1. commit mode
    s = src(cells[i_mode])
    assert s.count(ANCHOR_MODE) == 1
    cells[i_mode]['source'] = s.replace(ANCHOR_MODE, f"COMMIT_MODE = '{args.commit_mode}'")
    # 3. one line in the run cell (after the base ensemble, before outsiders and consensus)
    s = src(cells[i_run])
    assert s.count(ANCHOR_RUN) == 1 and s.count(ANCHOR_ENS) == 1 and s.index(ANCHOR_ENS) < s.index(ANCHOR_RUN)
    cells[i_run]['source'] = s.replace(ANCHOR_RUN, '    HR_INFO = hr_member()\n' + ANCHOR_RUN)
    # 2. new cell with the embedded sources
    sources = {n: (EXP / n).read_text(encoding='utf-8') for n in ('hr_model.py', 'hr_stage.py')}
    shas = {n: hashlib.sha256(t.encode('utf-8')).hexdigest() for n, t in sources.items()}
    cell = (HERE / 'hr_cell.py').read_text(encoding='utf-8')
    assert cell.count('__HR_SOURCES__') == 1 and cell.count('__HR_SHA256__') == 1
    cell = cell.replace('__HR_SOURCES__', repr(sources)).replace('__HR_SHA256__', repr(shas))
    w_line = 'NEURAL_WEIGHTS = dict(public=1.0, ours=1.0, hr=1.0)'
    assert cell.count(w_line) == 1
    cell = cell.replace(w_line, f'NEURAL_WEIGHTS = dict(public=1.0, ours=1.0, hr={args.hr_weight!r})')
    compile(cell, 'hr_cell', 'exec')
    new_cell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell}
    head = {'cell_type': 'markdown', 'metadata': {}, 'source': (
        '# Privado: base publica 0.495 + scorer de masa exacta (HR) en el ensamble neuronal\n\n'
        'Copia privada del notebook publico `taeyangg4/casmi26-lb-0-495-network-fr-p5-tail` '
        f'(sha256 `{sha[:16]}`), con tres cambios: modo de commit `{args.commit_mode}`, una celda nueva que define '
        f'`hr_member()` y una linea que la llama despues del ensamble de la base. Peso de HR: `{args.hr_weight}` '
        '(0 = base sin cambios). Todo lo demas es del autor original y de los autores que el acredita abajo.\n')}
    cells.insert(i_run, new_cell)
    cells.insert(0, head)
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    out = HERE / args.out
    out.mkdir(exist_ok=True)
    name = f'{args.slug}.ipynb'
    (out / name).write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')
    base_meta = json.loads((SRC / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta = {
        'id': f'jarturo/{args.slug}', 'title': args.slug, 'code_file': name, 'language': 'python',
        'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': base_meta['dataset_sources'] + ([HR_DATASET] if args.hr_weight > 0 else []),
        'kernel_sources': base_meta['kernel_sources'], 'competition_sources': base_meta['competition_sources'],
        'model_sources': [], 'docker_image_pinning_type': 'original', 'docker_image': base_meta['docker_image'],
        'machine_shape': base_meta.get('machine_shape', 'NvidiaTeslaT4')}
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    (out / 'BUILD.json').write_text(json.dumps(dict(base_sha256=sha, hr_weight=args.hr_weight, commit_mode=args.commit_mode,
                                                    hr_sources_sha256=shas, cells=len(cells), run_cell=i_run + 2,
                                                    notebook_sha256=hashlib.sha256((out / name).read_bytes()).hexdigest()),
                                               indent=1), encoding='utf-8')
    print('generado', out / name, (out / name).stat().st_size, 'bytes; celda de ejecucion', i_run + 2, '; fuentes', shas)


if __name__ == '__main__':
    main()

"""E5: arma la carpeta del dataset privado de codigo jarturo/casmi26-own-layers. No sube nada.

Lee una especificacion JSON (spec_casmi26-own-layers.json) y escribe en --out:
  manifest.json          formato 1; fija el sha256 del runner y de cada modulo. Determinista (sin fechas, orden fijo,
                         ASCII, LF): el mismo spec y las mismas fuentes dan el mismo sha256, que es el que build.py
                         --own-layers fija en la celda del cargador (loader_cell_v2.py);
  own_layers_runner.py   copia byte a byte de runner.py (esta carpeta);
  <nombre>.py            un archivo por modulo, en el orden del spec; un modulo "last" (GEN) tiene que ir el ultimo;
  dataset-metadata.json  para un futuro `kaggle datasets create/version` (privado). Aqui no se ejecuta.
Tipos de modulo:
  "file"  un .py propio copiado tal cual (ruta relativa al spec o absoluta);
  "gen"   la celda GEN-INSERT armada con las mismas fuentes y formulas que build.py --gen-in-dataset (gen_cell.py,
          gen/gen_worker.py, experiments/gen_insert_20261123/kaggle/len_trees.npz: cuerpo con sha256 b028cd7d... para las
          fuentes del 24-nov), con las tres lineas de parametros sustituidas (count == 1, las mismas f-strings de build.py)
          y un epilogo: GEN registra sus errores y deja submission.csv como estaba, pero bajo el runner un error tiene que
          terminar el proceso con codigo != 0 para que la corrida de commit sea ruidosa (en el rerun el runner restaura y
          el cargador calla).
Un archivo que ya existe con el mismo contenido no se reescribe. --check compara la carpeta con lo que se armaria y no
escribe nada (codigo 1 si difiere).

usage: .venv\\Scripts\\python.exe -I submissions\\hr_exactmass_0495\\own_layers\\build_dataset.py --spec <spec.json> --out <carpeta> [--check]
"""
import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent            # submissions/hr_exactmass_0495/own_layers
SUB = HERE.parent                                 # submissions/hr_exactmass_0495
ROOT = HERE.parents[2]
FORMAT = 1
RUNNER_FILE = 'own_layers_runner.py'
GEN_LINES = ("GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = 0.7, 32, 'sim', False, 0, None",
             'GEN_BUDGET_S, GEN_DEADLINE_H = 7200, 8.0',
             "GEN_STRATUM = 'all'")
GEN_EPILOGUE = (
    "\n"
    "# ---- OWN LAYERS epilogue (own_layers/build_dataset.py): the cell above logs its errors and leaves submission.csv as it\n"
    "# was; under the own-layers runner an error must also end this process with a non-zero exit code, so that the commit\n"
    "# run is loud (the runner restores submission.csv again and the loader cell raises; in the scoring rerun it is silent)\n"
    "if _grep.get('error'):\n"
    "    raise SystemExit('GEN_INSERT failed: ' + str(_grep['error'])[:300])\n")
KEYS = ('name', 'file', 'sha256', 'bytes', 'budget_s', 'end_h', 'min_s', 'leader', 'last', 'datasets', 'source')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def gen_params(p):
    """(old, new) of the three parameter lines, with build.py's formulas (argparse gives floats for tau/deadline/margin)."""
    tau, dl = float(p['tau']), float(p['deadline_h'])
    margin = None if p.get('margin') is None else float(p['margin'])
    samples, order, stratum = int(p.get('samples', 32)), p.get('order', 'sim'), p.get('stratum', 'all')
    assert samples % 32 == 0 and samples >= 32, samples
    assert order in ('sim', 'freq') and stratum in ('all', 'restpos'), (order, stratum)
    new1 = (f'GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = {tau!r}, {samples!r}, {order!r}, '
            f'{bool(p.get("promote", False))!r}, {int(p.get("max_heavy", 0))!r}, {margin!r}')
    new2 = f'GEN_BUDGET_S, GEN_DEADLINE_H = {int(p["budget_s"])!r}, {dl!r}'
    new3 = f'GEN_STRATUM = {stratum!r}'
    return [(GEN_LINES[0], new1), (GEN_LINES[1], new2), (GEN_LINES[2], new3)]


def gen_body():
    """The GEN cell body with the default parameter lines, exactly as build.py --gen-in-dataset writes gen_cell_body.py."""
    gc = (SUB / 'gen_cell.py').read_text(encoding='utf-8')
    worker = (SUB / 'gen' / 'gen_worker.py').read_text(encoding='utf-8')
    trees = (ROOT / 'experiments/gen_insert_20261123/kaggle/len_trees.npz').read_bytes()
    assert gc.count('__GEN_WORKER__') == 1 and gc.count('__GEN_LEN_B64__') == 1
    assert all(gc.count(x) == 1 for x in GEN_LINES)
    body = gc.replace('__GEN_WORKER__', repr(worker)).replace('__GEN_LEN_B64__', repr(base64.b64encode(trees).decode('ascii')))
    compile(body, 'gen_cell_body', 'exec')
    return body, dict(worker_sha256=sha256_bytes(worker.encode('utf-8')), len_trees_sha256=sha256_bytes(trees))


def gen_module(p):
    """-> (module text, provenance). Module = body with the three lines swapped + epilogue."""
    body, prov = gen_body()
    prov['body_sha256'] = sha256_bytes(body.encode('utf-8'))
    if p.get('body_sha256'):
        assert prov['body_sha256'] == p['body_sha256'], ('the GEN sources changed', prov['body_sha256'])
    pairs = gen_params(p)
    text = body
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    text += GEN_EPILOGUE
    compile(text, 'own_layer_gen', 'exec')
    prov['params'] = [list(x) for x in pairs]
    return text, prov


def plan(spec, spec_dir):
    """-> (files {name: bytes}, manifest dict). Every check of the spec is here."""
    mods = spec['modules']
    names = [m['name'] for m in mods]
    assert mods, 'no module'
    assert len(set(names)) == len(names), f'repeated module names {names}'
    assert all(re.fullmatch(r'[a-z][a-z0-9_]{0,40}', n) for n in names), f'module names must be [a-z][a-z0-9_]* {names}'
    assert not any(m.get('last') for m in mods[:-1]), 'a module marked last (GEN) must be the last one of the manifest'
    runner = (HERE / 'runner.py').read_bytes()
    files = {RUNNER_FILE: runner}
    entries = []
    for m in mods:
        budget, end_h, min_s = float(m['budget_s']), float(m['end_h']), float(m.get('min_s', 0))
        assert budget > 0 and 0 < end_h < 9 and 0 <= min_s < budget, (m['name'], budget, end_h, min_s)
        if m['kind'] == 'gen':
            text, prov = gen_module(m['gen'])
            # the runner's cap is a backstop: GEN's own budget and deadline (+180 s for its workers) must come first
            assert budget >= int(m['gen']['budget_s']) + 300 and end_h >= float(m['gen']['deadline_h']) + 0.1, \
                'runner cap must leave room after GEN_BUDGET_S / GEN_DEADLINE_H'
            data = text.encode('utf-8')
        elif m['kind'] == 'file':
            path = Path(m['path'])
            path = path if path.is_absolute() else spec_dir / path
            data = path.read_bytes()
            compile(data, str(path), 'exec')
            prov = dict(path=m['path'], sha256=sha256_bytes(data))
        else:
            raise ValueError(f"unknown kind {m['kind']!r}")
        fname = m['name'] + '.py'
        assert fname != RUNNER_FILE and fname not in files
        files[fname] = data
        e = dict(name=m['name'], file=fname, sha256=sha256_bytes(data), bytes=len(data), budget_s=budget, end_h=end_h,
                 min_s=min_s, leader=bool(m.get('leader', False)), last=bool(m.get('last', False)),
                 datasets=list(m.get('datasets', [])), source=prov)
        entries.append({k: e[k] for k in KEYS})
    manifest = dict(format=FORMAT, dataset=spec['dataset'], runner=dict(file=RUNNER_FILE, sha256=sha256_bytes(runner)),
                    modules=entries)
    files['manifest.json'] = (json.dumps(manifest, indent=1, ensure_ascii=True) + '\n').encode('ascii')
    meta = dict(title=spec['dataset'].split('/')[1], id=spec['dataset'], licenses=[dict(name='other')],
                subtitle=spec.get('subtitle', 'Private: own notebook layers and their runner (CASMI 2026)'),
                description=spec.get('description', 'Private. Our own notebook layers; the notebook pins manifest.json by sha256.'))
    files['dataset-metadata.json'] = (json.dumps(meta, indent=2, ensure_ascii=True) + '\n').encode('ascii')
    return files, manifest


def build(spec_path, out, check=False, quiet=False):
    """-> (manifest sha256, manifest, differences). Writes only files whose content changes (none with check=True)."""
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    files, manifest = plan(spec, spec_path.resolve().parent)
    out = Path(out)
    diff = [n for n, b in files.items() if not (out / n).is_file() or (out / n).read_bytes() != b]
    extra = sorted(p.name for p in out.glob('*') if p.name not in files) if out.is_dir() else []
    if not check:
        out.mkdir(parents=True, exist_ok=True)
        for n in diff:
            (out / n).write_bytes(files[n])
    sha = sha256_bytes(files['manifest.json'])
    if not quiet:
        print(('CHECK ' if check else '') + f'{out}: manifest sha256 {sha}')
        for e in manifest['modules']:
            print(f"  {e['name']:<12} {e['file']:<16} {e['bytes']:>8} B  sha256 {e['sha256'][:16]}  cap {e['budget_s']:.0f} s / {e['end_h']} h"
                  f"  min {e['min_s']:.0f} s  leader={e['leader']} last={e['last']}")
        print(f"  runner {RUNNER_FILE} sha256 {manifest['runner']['sha256'][:16]}")
        print('  ' + ('differs: ' if check else 'written: ') + (', '.join(diff) if diff else 'nothing (identical)'))
        if extra:
            print('  WARNING: files not in the manifest (they would be uploaded, never run):', ', '.join(extra))
    return sha, manifest, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    _, _, diff = build(a.spec, a.out, a.check)
    if a.check and diff:
        sys.exit(1)


if __name__ == '__main__':
    main()

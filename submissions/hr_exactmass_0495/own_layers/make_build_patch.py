"""E5: escribe el parche de submissions/hr_exactmass_0495/build.py que anade --own-layers y --own-layers-run. No toca build.py.

Lee build.py, aplica en memoria cuatro inserciones exactas (cada ancla aparece una sola vez), escribe la copia parcheada en
--patched (fuera del repo: scratchpad) y el diff unificado en --diff (build_py_own_layers.diff, rutas a/ b/ desde la raiz
del repo, finales de linea CRLF como el archivo). Comprobar con `git apply --check` antes de aplicarlo.

Opciones nuevas de build.py:
  --own-layers <carpeta del dataset o su manifest.json>   anade la celda del cargador (loader_cell_v2.py) con el sha256
        del manifiesto fijado, despues de todas las capas; una celda GEN en linea o el cargador viejo de GEN (--gen) quedan
        despues de ella; si el manifiesto trae GEN (modulo "last"), --gen se rechaza (GEN correria dos veces);
        anade a dataset_sources el dataset del manifiesto y los "datasets" de cada modulo elegido; BUILD.json gana la
        clave own_layers. Sin la opcion, el notebook, kernel-metadata.json y BUILD.json salen identicos.
  --own-layers-run a,b   modulos del manifiesto que corren (por defecto todos, siempre en el orden del manifiesto).

usage: .venv\\Scripts\\python.exe -I submissions\\hr_exactmass_0495\\own_layers\\make_build_patch.py --patched <archivo> --diff <archivo>
"""
import argparse
import difflib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / 'build.py'
REL = 'submissions/hr_exactmass_0495/build.py'

ARGS_ANCHOR = "    ap.add_argument('--fixes', default='', help='comma list of private one-line fixes to the 0.509 base: ' + ','.join(FIXES))\n"
ARGS_NEW = (
    "    ap.add_argument('--own-layers', default=None, help='E5: folder (or manifest.json) of the private code dataset built by own_layers/build_dataset.py; '\n"
    "                    \"one loader cell pinned to the manifest's sha256 runs its modules after every other layer (GEN last)\")\n"
    "    ap.add_argument('--own-layers-run', default='', help='E5: comma list of the manifest modules to run (default: all, always in manifest order)')\n")
GEN_ANCHOR = "    gen_shas = None\n    if args.gen is not None:\n"
OL_BLOCK = (
    "    ol_info = None\n"
    "    if args.own_layers:\n"
    "        # E5 (own_layers/): our layers live in a private code dataset and the notebook gets one loader cell (<= 2 KB) that pins\n"
    "        # the sha256 of its manifest.json (the manifest pins the runner and every module). The cell goes after every other\n"
    "        # layer; an inline GEN cell or the old GEN loader (--gen) still comes after it; a GEN module of the manifest runs last in it.\n"
    "        ol_mp = Path(args.own_layers)\n"
    "        ol_mp = ol_mp / 'manifest.json' if ol_mp.is_dir() else ol_mp\n"
    "        ol_raw = ol_mp.read_bytes()\n"
    "        ol_man = json.loads(ol_raw.decode('utf-8'))\n"
    "        ol_run = [x for x in args.own_layers_run.split(',') if x] or None\n"
    "        ol_names = [m['name'] for m in ol_man['modules']]\n"
    "        assert ol_run is None or (len(set(ol_run)) == len(ol_run) and set(ol_run) <= set(ol_names)), ('modules not in the manifest', ol_run, ol_names)\n"
    "        ol_sel = [m for m in ol_man['modules'] if ol_run is None or m['name'] in ol_run]\n"
    "        assert ol_sel and not any(m.get('last') for m in ol_sel[:-1]), 'a module marked last (GEN) is not the last one'\n"
    "        assert args.gen is None or not any(m.get('last') for m in ol_sel), 'GEN runs from the manifest: drop --gen (or leave GEN out of --own-layers-run)'\n"
    "        ol_lc = (HERE / 'own_layers' / 'loader_cell_v2.py').read_text(encoding='utf-8')\n"
    "        assert ol_lc.count('__OL_MANIFEST_SHA__') == 1 and ol_lc.count('__OL_RUN__') == 1\n"
    "        ol_sha = hashlib.sha256(ol_raw).hexdigest()\n"
    "        ol_lc = ol_lc.replace('__OL_MANIFEST_SHA__', repr(ol_sha)).replace('__OL_RUN__', repr(ol_run))\n"
    "        compile(ol_lc, 'own_layers_loader', 'exec')\n"
    "        cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': ol_lc})\n"
    "        ol_info = dict(manifest_sha256=ol_sha, dataset=ol_man['dataset'], run=[m['name'] for m in ol_sel], modules={m['name']: m['sha256'] for m in ol_sel},\n"
    "                       datasets=[ol_man['dataset']] + [d for m in ol_sel for d in m.get('datasets', [])])\n"
    "        head['source'] += f\"Capas propias del dataset privado `{ol_man['dataset']}` (manifiesto `{ol_sha[:16]}`): `{','.join(ol_info['run'])}`.\\n\"\n")
META_ANCHOR = "    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')\n"
META_NEW = ("    if ol_info:\n"
            "        meta['dataset_sources'] += [d for d in dict.fromkeys(ol_info['datasets']) if d not in meta['dataset_sources']]\n")
BJ_ANCHOR = "notebook_sha256=hashlib.sha256((out / name).read_bytes()).hexdigest()),\n"
BJ_NEW = "notebook_sha256=hashlib.sha256((out / name).read_bytes()).hexdigest(), **({'own_layers': ol_info} if ol_info else {})),\n"


def patched_text(orig):
    t = orig.replace('\r\n', '\n')
    for anchor, new in ((ARGS_ANCHOR, ARGS_NEW + ARGS_ANCHOR), (GEN_ANCHOR, OL_BLOCK + GEN_ANCHOR),
                        (META_ANCHOR, META_NEW + META_ANCHOR), (BJ_ANCHOR, BJ_NEW)):
        assert t.count(anchor) == 1, anchor[:80]
        t = t.replace(anchor, new)
    compile(t, 'build_patched', 'exec')
    return t.replace('\n', '\r\n') if '\r\n' in orig else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patched', required=True)
    ap.add_argument('--diff', required=True)
    a = ap.parse_args()
    orig = BUILD.read_bytes().decode('utf-8')
    assert orig.endswith('\n')
    new = patched_text(orig)
    Path(a.patched).write_bytes(new.encode('utf-8'))
    lines = difflib.unified_diff(orig.splitlines(keepends=True), new.splitlines(keepends=True), fromfile='a/' + REL, tofile='b/' + REL, n=3)
    diff = f'diff --git a/{REL} b/{REL}\n' + ''.join(lines)
    Path(a.diff).write_bytes(diff.encode('utf-8'))
    print('patched copy', a.patched, len(new.encode('utf-8')), 'bytes; diff', a.diff, len(diff.encode('utf-8')), 'bytes;',
          sum(1 for l in diff.splitlines() if l.startswith('+') and not l.startswith('+++')), 'lines added,',
          sum(1 for l in diff.splitlines() if l.startswith('-') and not l.startswith('---')), 'removed')


if __name__ == '__main__':
    main()

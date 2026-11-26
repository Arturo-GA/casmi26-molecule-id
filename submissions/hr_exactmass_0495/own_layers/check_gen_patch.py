"""E5: paridad de GEN, parche de build.py, bytes del notebook y prueba de extremo a extremo del modulo GEN real.

  1. Paridad de GEN: el cuerpo que arma build_dataset.py tiene el sha256 que fija FIX3 (BUILD.json y la ultima celda del
     notebook) y es identico a datasets/casmi26-gen-insert/gen_cell_body.py; las sustituciones de parametros del spec son
     exactamente GEN_PARAMS de la ultima celda de FIX3; gen.py del dataset = cuerpo + esas sustituciones + epilogo; compila;
     build_dataset.py --check no encuentra diferencias en la carpeta del dataset.
  2. Parche: `git apply --check` en el repo; aplicado a una copia fuera del repo da la copia parcheada byte a byte.
  3. build.py parcheado, ejecutado con __file__ = submissions/hr_exactmass_0495/build.py y TODAS sus escrituras forzadas al
     scratchpad (open/os.* de escritura fuera de el lanzan PermissionError):
       (a) argumentos de FIX3 sin opciones nuevas: notebook sha256 bcf322fb..., kernel-metadata.json y BUILD.json identicos;
       (b) FIX3 + --own-layers con un dataset de un modulo nulo: GEN conserva su cargador viejo y queda ultimo;
       (c) FIX3 con GEN movido al manifiesto (sin --gen*) + --own-layers con el dataset real;
       (d) --gen junto con un manifiesto que trae GEN: se rechaza; (e) --own-layers-run con un nombre inexistente: se rechaza.
     Bytes de cada notebook y margen frente a 1 MiB; las celdas nuevas compilan.
  4. Extremo a extremo (solo si torch NO esta instalado aqui): la celda del notebook (c), con el dataset real copiado a una
     carpeta temporal, ejecuta el gen.py real en un proceso hijo; sin torch GEN falla en su primera importacion (no carga
     pesos), el epilogo da codigo 1, el runner restaura y la celda lanza en commit y calla en rerun.

usage: .venv\\Scripts\\python.exe -I own_layers\\check_gen_patch.py --dataset <carpeta del dataset real> --patched <build.py parcheado>
                                     --diff <diff> --tmp <carpeta temporal nueva en el scratchpad> --run-dir <carpeta de corrida>
"""
import argparse
import ast
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parent
ROOT = HERE.parents[2]
BUILD = SUB / 'build.py'
FIX3 = SUB / 'kernel_v_0509_gen_fix3'
FIX3_NB_SHA = 'bcf322fba5584162da158a2eb0e18ade6a82fffdbf81ea2a8159005691771be3'
LIMIT = 1048576
FIX3_ARGS = ['--base', 'ishan_0509', '--hr-weight', '0', '--commit-mode', 'smoke', '--slug', 'casmi26-v-gen-fix3-0509',
             '--fixes', 'mass_prior,massbank,vt_lo']
GEN_ARGS = ['--gen', '0.7', '--gen-deadline-h', '8.25', '--gen-stratum', 'restpos', '--gen-in-dataset']
_s = importlib.util.spec_from_file_location('own_layers_build_dataset', HERE / 'build_dataset.py')
BD = importlib.util.module_from_spec(_s)
_s.loader.exec_module(BD)
RESULTS = []


def check(what, ok, detail=''):
    RESULTS.append(dict(check=what, ok=bool(ok), detail=str(detail)[:400]))
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + (f' -- {detail}' if detail else ''), flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


@contextlib.contextmanager
def writes_only_under(root):
    """Every write (open in w/a/x/+ mode, Path.mkdir of a new folder, os.replace/rename/remove/unlink/mkdir/makedirs)
    outside `root` raises PermissionError while the block runs."""
    root = os.path.normcase(os.path.realpath(root))

    def ok(p):
        rp = os.path.normcase(os.path.realpath(os.fspath(p)))
        if not (rp == root or rp.startswith(root + os.sep)):
            raise PermissionError(f'write outside the scratchpad blocked: {rp}')

    real = dict(open=io.open, mkdir=pathlib.Path.mkdir, os={n: getattr(os, n) for n in ('replace', 'rename', 'remove', 'unlink', 'mkdir', 'makedirs')})

    def g_open(file, mode='r', *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in 'wax+'):
            ok(file)
        return real['open'](file, mode, *a, **k)

    def g_mkdir(self, *a, **k):
        if not self.exists():
            ok(self)
        return real['mkdir'](self, *a, **k)

    def g_os(name):
        def f(p, *a, **k):
            ok(a[0] if name in ('replace', 'rename') and a else p)
            if name in ('replace', 'rename'):
                ok(p)
            return real['os'][name](p, *a, **k)
        return f

    io.open = builtins.open = g_open
    pathlib.Path.mkdir = g_mkdir
    for n in real['os']:
        setattr(os, n, g_os(n))
    try:
        yield
    finally:
        io.open = builtins.open = real['open']
        pathlib.Path.mkdir = real['mkdir']
        for n, f in real['os'].items():
            setattr(os, n, f)


def run_build(code, argv, scratch):
    g = {'__name__': '__main__', '__file__': str(BUILD)}
    old, out, err = sys.argv, io.StringIO(), None
    sys.argv = ['build.py'] + argv
    try:
        with writes_only_under(scratch), contextlib.redirect_stdout(out):
            exec(compile(code, str(BUILD), 'exec'), g)
    except BaseException as e:
        err = e
    finally:
        sys.argv = old
    return err, out.getvalue()


def main():
    ap = argparse.ArgumentParser()
    for k in ('--dataset', '--patched', '--diff', '--tmp', '--run-dir'):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    tmp = Path(a.tmp)
    assert not tmp.exists() or not any(tmp.iterdir()), 'use a new, empty temporary folder'
    tmp.mkdir(parents=True, exist_ok=True)
    ds = Path(a.dataset)
    info = dict(build_py_sha256=sha(BUILD.read_bytes()))

    print('== 1. GEN parity')
    fix3_nb = json.loads((FIX3 / 'casmi26-v-gen-fix3-0509.ipynb').read_text(encoding='utf-8'))
    fix3_build = json.loads((FIX3 / 'BUILD.json').read_text(encoding='utf-8'))
    last = src(fix3_nb['cells'][-1])
    line = [l for l in last.splitlines() if l.startswith('GEN_PARAMS = ')]
    fix3_params = [list(x) for x in ast.literal_eval(line[0][len('GEN_PARAMS = '):])]
    body, prov = BD.gen_body()
    body_sha = sha(body.encode('utf-8'))
    old_body = (ROOT / 'datasets/casmi26-gen-insert/gen_cell_body.py').read_bytes()
    check('GEN body sha256 = FIX3 BUILD.json pin = pin in the FIX3 last cell',
          body_sha == fix3_build['gen_sources_sha256']['body'] and repr(body_sha) in last, body_sha)
    check('GEN body = datasets/casmi26-gen-insert/gen_cell_body.py byte for byte', old_body == body.encode('utf-8'), len(old_body))
    check('worker and len_trees sha256 = FIX3 BUILD.json',
          prov['worker_sha256'] == fix3_build['gen_sources_sha256']['worker'] and prov['len_trees_sha256'] == fix3_build['gen_sources_sha256']['len_trees'])
    spec = json.loads((HERE / 'spec_casmi26-own-layers.json').read_text(encoding='utf-8'))
    gm = [m for m in spec['modules'] if m['kind'] == 'gen'][0]
    pairs = [list(x) for x in BD.gen_params(gm['gen'])]
    check('spec substitutions = GEN_PARAMS of the FIX3 last cell', pairs == fix3_params, pairs)
    expected = old_body.decode('utf-8')
    for o, n in fix3_params:
        expected = expected.replace(o, n)
    expected = (expected + BD.GEN_EPILOGUE).encode('utf-8')
    gen_py = (ds / 'gen.py').read_bytes()
    check('dataset gen.py = FIX3 body + FIX3 GEN_PARAMS + epilogue, byte for byte', gen_py == expected, (len(gen_py), len(expected)))
    compile(gen_py, 'gen.py', 'exec')
    check('gen.py compiles', True)
    man_raw = (ds / 'manifest.json').read_bytes()
    man = json.loads(man_raw)
    check('manifest pins gen.py and the runner',
          man['modules'][-1]['sha256'] == sha(gen_py) and man['runner']['sha256'] == sha((HERE / 'runner.py').read_bytes()) == sha((ds / BD.RUNNER_FILE).read_bytes()))
    _, _, diff = BD.build(HERE / 'spec_casmi26-own-layers.json', ds, check=True, quiet=True)
    check('build_dataset.py --check: dataset folder up to date', diff == [], diff)
    info['manifest_sha256'] = sha(man_raw)
    info['gen_module'] = dict(bytes=len(gen_py), sha256=sha(gen_py), body_sha256=body_sha)

    print('== 2. patch')
    p = subprocess.run(['git', 'apply', '--check', '-v', a.diff], cwd=ROOT, capture_output=True, text=True)
    check('git apply --check on the repo', p.returncode == 0, (p.stdout + p.stderr).strip()[-300:])
    ap_dir = tmp / 'apply_copy'
    (ap_dir / 'submissions/hr_exactmass_0495').mkdir(parents=True)
    shutil.copyfile(BUILD, ap_dir / 'submissions/hr_exactmass_0495/build.py')
    p = subprocess.run(['git', 'apply', a.diff], cwd=ap_dir, capture_output=True, text=True)
    applied = (ap_dir / 'submissions/hr_exactmass_0495/build.py').read_bytes()
    patched = Path(a.patched).read_bytes()
    check('patch applied to a copy outside the repo = patched copy byte for byte', p.returncode == 0 and applied == patched, (p.returncode, p.stderr[-200:]))
    code = patched.decode('utf-8')

    print('== 3. patched build.py (writes forced to the scratchpad)')
    sizes = {}
    noop_dir = tmp / 'noop_src'
    noop_dir.mkdir()
    (noop_dir / 'noop.py').write_text('print("noop layer", IS_RERUN, flush=True)\n', encoding='utf-8')
    (noop_dir / 'spec.json').write_text(json.dumps(dict(dataset='jarturo/casmi26-own-layers', modules=[
        dict(name='noop', kind='file', path='noop.py', budget_s=60, end_h=8.5, min_s=0)])), encoding='utf-8')
    noop_ds = tmp / 'noop_ds'
    BD.build(noop_dir / 'spec.json', noop_ds, quiet=True)
    configs = dict(a=FIX3_ARGS + GEN_ARGS, b=FIX3_ARGS + GEN_ARGS + ['--own-layers', str(noop_ds)],
                   c=FIX3_ARGS + ['--own-layers', str(ds)], d=FIX3_ARGS + GEN_ARGS + ['--own-layers', str(ds)],
                   e=FIX3_ARGS + ['--own-layers', str(ds), '--own-layers-run', 'nope'])
    nbs = {}
    for k, argv in configs.items():
        out = tmp / f'build_{k}'
        err, txt = run_build(code, argv + ['--out', str(out)], tmp)
        nbp = out / 'casmi26-v-gen-fix3-0509.ipynb'
        if k in ('d', 'e'):
            want = 'GEN runs from the manifest' if k == 'd' else 'modules not in the manifest'
            check(f'({k}) rejected: {want}', isinstance(err, AssertionError) and want in str(err) and not nbp.exists(), repr(err)[:200])
            continue
        check(f'({k}) build ran', err is None, repr(err)[:300])
        if err is not None:
            continue
        raw = nbp.read_bytes()
        nbs[k] = json.loads(raw.decode('utf-8'))
        sizes[k] = dict(bytes=len(raw), margin=LIMIT - len(raw), sha256=sha(raw), cells=len(nbs[k]['cells']))
        print(f'     ({k}) {len(raw):,} bytes, margin {LIMIT - len(raw):,}, {len(nbs[k]["cells"])} cells, sha256 {sha(raw)[:16]}', flush=True)
    if 'a' in nbs:
        check('(a) without the new options: notebook = FIX3 byte for byte', sizes['a']['sha256'] == FIX3_NB_SHA, sizes['a']['sha256'])
        for f in ('kernel-metadata.json', 'BUILD.json'):
            check(f'(a) {f} = FIX3 byte for byte', (tmp / 'build_a' / f).read_bytes() == (FIX3 / f).read_bytes())
    ol_cells = {}
    for k in ('b', 'c'):
        if k not in nbs:
            continue
        cells = nbs[k]['cells']
        idx = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith('# ===== Private addition: OWN LAYERS')]
        check(f'({k}) exactly one own-layers cell', len(idx) == 1, idx)
        if len(idx) != 1:
            continue
        cell = cells[idx[0]]
        ol_cells[k] = cell
        compile(src(cell), f'own_layers_{k}', 'exec')
        enc = len(json.dumps(cell, ensure_ascii=False).encode('utf-8')) + 2
        sizes[k]['own_layers_cell_in_notebook'] = enc
        check(f'({k}) own-layers cell compiles, <= 2048 bytes in the notebook', enc <= 2048, enc)
        bj = json.loads((tmp / f'build_{k}' / 'BUILD.json').read_text())
        md = json.loads((tmp / f'build_{k}' / 'kernel-metadata.json').read_text())
        check(f'({k}) BUILD.json own_layers + dataset in kernel-metadata', 'own_layers' in bj and 'jarturo/casmi26-own-layers' in md['dataset_sources'], bj.get('own_layers'))
    if 'b' in nbs and 'a' in nbs:
        cb, ca = nbs['b']['cells'], nbs['a']['cells']
        check('(b) GEN loader still last and identical to FIX3; own-layers cell right before it; the rest as FIX3',
              src(cb[-1]) == src(ca[-1]) and src(cb[-2]).startswith('# ===== Private addition: OWN LAYERS')
              and [src(c) for c in cb[1:-2]] == [src(c) for c in ca[1:-1]])
    if 'c' in nbs and 'a' in nbs:
        cc, ca = nbs['c']['cells'], nbs['a']['cells']
        md = json.loads((tmp / 'build_c' / 'kernel-metadata.json').read_text())
        check('(c) own-layers cell last, old GEN loader gone, cells 1..50 as FIX3',
              src(cc[-1]).startswith('# ===== Private addition: OWN LAYERS') and not any('GEN_BODY_SHA256' in src(c) for c in cc)
              and [src(c) for c in cc[1:-1]] == [src(c) for c in ca[1:-1]])
        check('(c) GEN datasets attached through the manifest',
              all(d in md['dataset_sources'] for d in ('jarturo/casmi26-mist-ft', 'kvswim/frigidckpts-casmi26', 'jarturo/casmi26-gen-insert')), md['dataset_sources'][-4:])
        check('(c) loader cell pins the real manifest sha256', repr(info['manifest_sha256']) in src(cc[-1]))
        check('(c) notebook does not grow (margin >= 5,642 bytes)', sizes['c']['margin'] >= 5642, sizes['c']['margin'])
    if 'a' in sizes:
        for k in ('b', 'c'):
            if k in sizes:
                sizes[k]['delta_vs_fix3'] = sizes[k]['bytes'] - sizes['a']['bytes']
    info['notebooks'] = sizes

    print('== 4. end to end: notebook (c) cell + real dataset + real gen.py in a child process (no torch here)')
    if importlib.util.find_spec('torch') is not None:
        check('end to end skipped: torch is installed here (GEN would try the GPU path)', True)
    elif 'c' in ol_cells:
        e2e = {}
        for mode in ('commit', 'rerun'):
            root = tmp / f'e2e_{mode}'
            inp, work = root / 'input' / 'casmi26-own-layers', root / 'working'
            shutil.copytree(ds, inp)
            work.mkdir(parents=True)
            sub = b'molecule_id,smiles\nm0,CCO;CCN;CCC\nm1,c1ccccc1;Cc1ccccc1\n'
            (work / 'submission.csv').write_bytes(sub)
            env_keys = dict(OL_WORK=str(work), OL_INPUT=str(root / 'input'), MIST_INPUT_DIR=str(root / 'input'), MIST_WORKING_DIR=str(work))
            saved = {k: os.environ.get(k) for k in list(env_keys) + ['KAGGLE_IS_COMPETITION_RERUN']}
            os.environ.update(env_keys)
            os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
            g, out, raised = dict(IS_RERUN=(mode == 'rerun'), NB_T0=time.time()), io.StringIO(), None
            t = time.time()
            with contextlib.redirect_stdout(out):
                try:
                    exec(compile(src(ol_cells['c']), 'own_layers_c', 'exec'), g)
                except BaseException as e:
                    raised = e
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            rep = json.loads((work / 'own_layers_report.json').read_text())
            gr = json.loads((work / 'gen_insert_report.json').read_text()) if (work / 'gen_insert_report.json').is_file() else {}
            log = (work / 'casmi26_own_gen.log').read_text(errors='replace')
            m0 = rep['modules'][0] if rep['modules'] else {}
            e2e[mode] = dict(seconds=round(time.time() - t, 2), raised=repr(raised)[:120], module=m0, gen_report_error=gr.get('error'))
            print(f'     {mode}: {e2e[mode]["seconds"]} s, raised={type(raised).__name__ if raised else None}, gen: {m0.get("status")} {m0.get("error")}', flush=True)
            check(f'e2e/{mode}: gen.py ran in a child (sha256 ok) and failed on the missing torch import',
                  m0.get('status') == 'failed' and m0.get('exit_code') == 1 and "No module named 'torch'" in (gr.get('error') or '') and 'GEN_INSERT failed' in log, m0)
            check(f'e2e/{mode}: submission.csv unchanged byte for byte', (work / 'submission.csv').read_bytes() == sub)
            check(f'e2e/{mode}: ' + ('cell raises' if mode == 'commit' else 'cell silent'),
                  isinstance(raised, RuntimeError) and 'gen' in str(raised) if mode == 'commit' else raised is None, repr(raised))
        info['end_to_end'] = e2e

    check('repo build.py unchanged after all the checks', sha(BUILD.read_bytes()) == info['build_py_sha256'], info['build_py_sha256'])
    n_ok = sum(x['ok'] for x in RESULTS)
    Path(a.run_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.run_dir) / 'check_results.json').write_text(json.dumps(dict(passed=n_ok, total=len(RESULTS), info=info, checks=RESULTS), indent=1), encoding='utf-8')
    print('== info:', json.dumps(info, indent=1))
    print(f'== TOTAL: {n_ok}/{len(RESULTS)} checks passed')
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == '__main__':
    main()

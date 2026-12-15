"""Sube una vez jarturo/casmi26-medchem-probe a Kaggle (solo CPU; Kaggle lo ejecuta al subirlo). No envia nada.

Aprobacion: Arturo, 2026-12-06 ~00:50 UTC (5-dic ~19:50 hora de Peru): "Si, subela y enviala", respuesta a
"Construyo la sonda en solitario solo CPU, la subo y hago 1 envio?". Cubre esta subida y un envio de la version.

Comprobaciones antes de subir; cualquier fallo detiene sin subir:
  * check_b.log y check_c.log terminan con "0 fallos" y exit 0 (paridad con el panel y corrida local de punta a punta);
  * kernel/kernel.py tiene el sha256 que produce build.py ahora mismo (se regenera en memoria y se compara);
  * kernel-metadata.json: id jarturo/casmi26-medchem-probe, privado, sin GPU, sin internet, fuente de la competencia;
  * el kernel todavia no existe en Kaggle;
  * kernel_push_v1.lock no existe; se crea de forma exclusiva justo antes de subir (registra el intento, no el exito).
Luego corre `kaggle kernels push -p submissions/medchem_probe_20261206/kernel -t 28800` y escribe
kernel_push_v1_receipt.txt. Sin reintentos.
Uso (raiz del repo): .venv\\Scripts\\python.exe -I submissions\\medchem_probe_20261206\\push.py [--check-only]
Codigos: 0 subido (o comprobaciones OK con --check-only), 2 fallo una comprobacion, 3 fallo el comando tras crear el lock.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KDIR = HERE / 'kernel'
SLUG = 'jarturo/casmi26-medchem-probe'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
VERSION = 2  # v1 (01:08:55Z) fallo a los 4 s al instalar RDKit: tomo el wheel cp310; v2 solo corrige esa eleccion
LOCK = HERE / f'kernel_push_v{VERSION}.lock'
RECEIPT = HERE / f'kernel_push_v{VERSION}_receipt.txt'
PREV_LOCK = HERE / f'kernel_push_v{VERSION - 1}.lock'
APPROVAL = ('Arturo, 2026-12-06 ~00:50 UTC (5-dic ~19:50 hora de Peru): "Si, subela y enviala" (pregunta: "Construyo la '
            'sonda en solitario solo CPU, la subo y hago 1 envio?"). Cubre la subida solo CPU y un envio. La version 1 fallo al '
            'instalar RDKit (wheel cp310 en Python 3.13) sin producir salida; la version 2 corrige solo eso.')
PERU = datetime.timezone(datetime.timedelta(hours=-5))


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def stamp(t):
    return f"{t.strftime('%Y-%m-%dT%H:%M:%SZ')} ({t.astimezone(PERU).strftime('%Y-%m-%d %H:%M')} hora de Peru)"


def kaggle(*args, timeout=300):
    exe = shutil.which('kaggle')
    assert exe, 'kaggle CLI no esta en el PATH'
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    p = subprocess.run([exe, '-W', *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=timeout, env=env, cwd=str(ROOT))
    out = '\n'.join(x for x in (p.stdout + '\n' + p.stderr).splitlines()
                    if x.strip() and 'outdated `kaggle` version' not in x)
    return p.returncode, out, [exe, '-W', *args]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rebuilt_sha():
    import importlib.util
    spec = importlib.util.spec_from_file_location('probe_build', HERE / 'build.py')
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    seg, lib_sha = b.lib_segments()
    parts = ["VOCABS = {'MC': V_MC}  # el kernel solo usa la fuente MC" if n == '@VOCABS' else seg[n] for n in b.ORDER]
    block = (f'# ---- copiado tal cual de experiments/medchem_source_20261206/lib.py (sha256 {lib_sha}) por build.py ----\n'
             + '\n\n\n'.join(parts) + '\n# ---- fin de la copia ----')
    text = (HERE / 'kernel_src.py').read_text(encoding='utf-8').replace('# @@LIB@@', block)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def checks():
    res = []

    def add(name, ok, detail):
        res.append(dict(check=name, ok=bool(ok), detail=detail))

    for part in ('b', 'c'):
        f = HERE / f'check_{part}.log'
        txt = f.read_text(encoding='utf-8', errors='replace') if f.exists() else ''
        add(f'check_contracts {part}', '\n0 fallos' in txt and f'exit_{part}=0' in txt, f.name)
    k_sha = sha256(KDIR / 'kernel.py')
    r_sha = rebuilt_sha()
    add('kernel.py = build.py actual', k_sha == r_sha, f'{k_sha} vs {r_sha}')
    meta = json.loads((KDIR / 'kernel-metadata.json').read_text(encoding='utf-8'))
    want = dict(id=SLUG, is_private=True, enable_gpu=False, enable_internet=False, code_file='kernel.py')
    bad = {k: meta.get(k) for k, v in want.items() if meta.get(k) != v}
    if meta.get('competition_sources') != [COMP]:
        bad['competition_sources'] = meta.get('competition_sources')
    add('kernel-metadata.json', not bad, 'ok' if not bad else json.dumps(bad))
    rc, out, _ = kaggle('kernels', 'status', SLUG)
    add(f'version {VERSION - 1} registrada y terminada en ERROR (se reconcilia antes de subir otra)',
        PREV_LOCK.exists() and 'has status' in out and 'error' in out.lower(), out.strip()[:200])
    add('lock ausente', not LOCK.exists(), str(LOCK.relative_to(ROOT)))
    return res, k_sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    res, k_sha = checks()
    for r in res:
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}")
    if any(not r['ok'] for r in res):
        print('STOP: fallo una comprobacion; no se subio nada.')
        return 2
    if a.check_only:
        print('CHECK-ONLY: todo pasa; sin lock ni subida.')
        return 0
    t0 = now_utc()
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump(dict(attempt=f'kaggle kernels push (solo CPU, version {VERSION})', slug=SLUG, created_utc=stamp(t0),
                       kernel_sha256=k_sha, approval=APPROVAL), fh, ensure_ascii=False, indent=1)
    try:
        rc, out, cmd = kaggle('kernels', 'push', '-p', str(KDIR.relative_to(ROOT)), '-t', '28800', timeout=900)
    except Exception as e:  # noqa: BLE001
        rc, out, cmd = -1, f'{type(e).__name__}: {e}', ['kaggle', '-W', 'kernels', 'push', '-p', str(KDIR)]
    t1 = now_utc()
    st_rc, st_out, _ = kaggle('kernels', 'status', SLUG)
    ok = rc == 0 and 'successfully pushed' in out.lower()
    lines = [f'Subida de {SLUG} (medchem_probe_20261206), solo CPU', '', f'Aprobacion: {APPROVAL}',
             f'Intento: {stamp(t0)} -> fin del comando: {stamp(t1)}',
             f'Comando (raiz del repo): {" ".join(["kaggle"] + cmd[1:])}', f'Codigo de salida: {rc}', 'Salida:', out, '',
             f'Estado leido despues ({stamp(now_utc())}): {st_out}', '', f'kernel.py sha256 {k_sha}', '',
             'Comprobaciones previas:'] + [f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}" for r in res]
    RECEIPT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())

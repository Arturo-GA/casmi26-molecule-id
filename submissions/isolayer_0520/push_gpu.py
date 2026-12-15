"""Pushes the GPU variant jarturo/casmi26-isolayer-0520 to Kaggle, once (isolayer_0520, 3-dic-2026).

Approval: Arturo, 3-dic-2026 ~21:45 UTC, answering "¿Apruebas subir la variante con GPU cuando vuelva la cuota
(4-dic 19:00 Perú)?" with "Si apruebo". Pushing a kernel version makes Kaggle run it (commit run on a T4 GPU, up to
~9 h of the weekly quota). It submits nothing to the competition: a submission needs its own approval.

Checks before pushing; any failure stops without pushing:
  * now >= 2026-12-05T00:00Z (GPU quota refresh) and `kaggle quota` shows >= 9.5 h of GPU left;
  * kernel/casmi26-isolayer-0520.ipynb has the sha256 recorded in kernel/BUILD.json, BUILD.json records the cell with
    PYTHONHASHSEED=0 (new_cell_sha256 5d07aba7...) and the notebook carries that cell last;
  * kernel-metadata.json: id jarturo/casmi26-isolayer-0520, private, GPU on, internet off, code_file the notebook,
    dataset jarturo/casmi26-isolayer and the competition among the sources;
  * the dataset jarturo/casmi26-isolayer is ready on Kaggle;
  * the kernel does not exist on Kaggle yet (no earlier version to reconcile);
  * kernel_push_gpu_v1.lock does not exist; it is created exclusively right before the push (it records the
    attempt, not its success).
Then it runs `kaggle kernels push -p submissions/isolayer_0520/kernel`, writes kernel_push_gpu_v1_receipt.txt
(checks, command, output, hashes, status read after the push) and prints the outcome. No retries.
Run (repo root): .venv\\Scripts\\python.exe -B submissions\\isolayer_0520\\push_gpu.py [--check-only]
  --check-only: all checks, with time and quota reported but not blocking; no lock, no push.
Exit codes: 0 pushed (or checks passed in --check-only), 2 a check failed (nothing pushed), 3 the push command failed
after the lock was created (reconcile with Kaggle before anything else).
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KDIR = HERE / 'kernel'
NB = KDIR / 'casmi26-isolayer-0520.ipynb'
SLUG = 'jarturo/casmi26-isolayer-0520'
DATASET = 'jarturo/casmi26-isolayer'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
REFRESH = datetime.datetime(2026, 12, 5, 0, 0, tzinfo=datetime.timezone.utc)
MIN_GPU_H = 9.5
CELL_SHA = '5d07aba7f43783cba7daef1e19e4d11bbf8e6c12930333c9eb005e47d8389975'
LOCK = HERE / 'kernel_push_gpu_v1.lock'
RECEIPT = HERE / 'kernel_push_gpu_v1_receipt.txt'
APPROVAL = ('Arturo, 2026-12-03 ~21:45 UTC: "Si apruebo" (pregunta: "¿Apruebas subir la variante con GPU cuando vuelva '
            'la cuota (4-dic 19:00 Perú)?"). Cubre solo la subida; el envío a la competencia requiere otra aprobación.')
PERU = datetime.timezone(datetime.timedelta(hours=-5))


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def stamp(t):
    return f"{t.strftime('%Y-%m-%dT%H:%M:%SZ')} ({t.astimezone(PERU).strftime('%Y-%m-%d %H:%M')} hora de Perú)"


def kaggle(*args, timeout=300):
    exe = shutil.which('kaggle')
    assert exe, 'kaggle CLI not found in PATH'
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    p = subprocess.run([exe, '-W', *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=timeout, env=env, cwd=str(ROOT))
    out = '\n'.join(x for x in (p.stdout + '\n' + p.stderr).splitlines()
                    if x.strip() and 'outdated `kaggle` version' not in x)
    return p.returncode, out, [exe, '-W', *args]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checks(check_only):
    res = []

    def add(name, ok, detail, blocking=True):
        res.append(dict(check=name, ok=bool(ok), blocking=blocking, detail=detail))

    t = now_utc()
    add('time after quota refresh', t >= REFRESH, f'now {stamp(t)}; refresh {stamp(REFRESH)}', blocking=not check_only)
    rc, out, _ = kaggle('quota')
    m = re.search(r'^GPU\s+([\d.]+)h\s+([\d.]+)h\s+([\d.]+)h\s+(\S+)', out, re.M)
    if m:
        used, left, total, refresh_at = float(m[1]), float(m[2]), float(m[3]), m[4]
        add('GPU quota left', left >= MIN_GPU_H,
            f'used {used:.2f} h, left {left:.2f} h of {total:.2f} h, refreshAt {refresh_at}; need >= {MIN_GPU_H} h',
            blocking=not check_only)
    else:
        add('GPU quota left', False, f'could not read `kaggle quota` (rc {rc}): {out[:300]}', blocking=not check_only)
    build = json.loads((KDIR / 'BUILD.json').read_text(encoding='utf-8'))
    nb_sha = sha256(NB)
    add('notebook sha256 = BUILD.json', nb_sha == build.get('notebook_sha256'), f'{nb_sha} vs {build.get("notebook_sha256")}')
    add('BUILD.json cell with PYTHONHASHSEED=0', build.get('new_cell_sha256') == CELL_SHA, str(build.get('new_cell_sha256')))
    nb = json.loads(NB.read_text(encoding='utf-8'))
    last = nb['cells'][-1]
    src = last['source'] if isinstance(last['source'], str) else ''.join(last['source'])
    add('last notebook cell is the isolayer cell', hashlib.sha256(src.encode('utf-8')).hexdigest() == CELL_SHA
        and "PYTHONHASHSEED='0'" in src, f'{len(nb["cells"])} cells')
    meta = json.loads((KDIR / 'kernel-metadata.json').read_text(encoding='utf-8'))
    want = dict(id=SLUG, is_private=True, enable_gpu=True, enable_internet=False, code_file=NB.name)
    bad = {k: meta.get(k) for k, v in want.items() if meta.get(k) != v}
    bad.update({'dataset_sources': 'missing ' + DATASET} if DATASET not in meta.get('dataset_sources', []) else {})
    bad.update({'competition_sources': 'missing ' + COMP} if COMP not in meta.get('competition_sources', []) else {})
    add('kernel-metadata.json', not bad, 'ok' if not bad else json.dumps(bad))
    rc, out, _ = kaggle('datasets', 'status', DATASET)
    add('dataset ready on Kaggle', rc == 0 and out.strip().endswith('ready'), out.strip()[:200])
    rc, out, _ = kaggle('kernels', 'status', SLUG)
    exists = 'has status' in out
    unknown = not exists and 'Cannot access kernel' not in out
    add('kernel not yet on Kaggle', not exists and not unknown, out.strip()[:200])
    add('lock absent (no earlier attempt)', not LOCK.exists(), str(LOCK.relative_to(ROOT)))
    return res, nb_sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    res, nb_sha = checks(a.check_only)
    for r in res:
        flag = 'PASS' if r['ok'] else ('FAIL' if r['blocking'] else 'not yet (not blocking in --check-only)')
        print(f"[{flag}] {r['check']}: {r['detail']}")
    failed = [r for r in res if r['blocking'] and not r['ok']]
    if failed:
        print(f'STOP: {len(failed)} blocking check(s) failed; nothing was pushed.')
        return 2
    if a.check_only:
        print('CHECK-ONLY: all blocking checks pass; no lock, no push.')
        return 0
    t0 = now_utc()
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump(dict(attempt='kaggle kernels push (GPU variant, version 1)', slug=SLUG, created_utc=stamp(t0),
                       notebook_sha256=nb_sha, approval=APPROVAL), fh, ensure_ascii=False, indent=1)
    try:
        rc, out, cmd = kaggle('kernels', 'push', '-p', str(KDIR.relative_to(ROOT)), timeout=900)  # as for the smokes
    except Exception as e:  # noqa: BLE001  (record any failure in the receipt)
        rc, out, cmd = -1, f'{type(e).__name__}: {e}', ['kaggle', '-W', 'kernels', 'push', '-p', str(KDIR)]
    t1 = now_utc()
    st_rc, st_out, _ = kaggle('kernels', 'status', SLUG)
    ok = rc == 0 and 'successfully pushed' in out.lower()
    lines = [f'Subida de la variante GPU {SLUG} (isolayer_0520)', '',
             f'Aprobación: {APPROVAL}', f'Intento: {stamp(t0)}  ->  fin del comando: {stamp(t1)}',
             f'Comando (desde la raíz del repo): {" ".join(["kaggle"] + cmd[1:])}', f'Código de salida: {rc}', 'Salida:', out, '',
             f'Estado leído después ({stamp(now_utc())}): {st_out}', '',
             f'Notebook: {NB.relative_to(ROOT)} sha256 {nb_sha}', f'Celda nueva (PYTHONHASHSEED=0): {CELL_SHA}', '',
             'Comprobaciones previas:'] + [f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}" for r in res]
    lines += ['', 'Resultado: ' + ('SUBIDO; Kaggle ejecuta la versión (corrida de commit). No se envió nada a la competencia.'
                                    if ok else 'FALLÓ el comando de subida: reconciliar con Kaggle antes de reintentar.')]
    RECEIPT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())

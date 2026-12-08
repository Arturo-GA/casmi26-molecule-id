"""Envia una vez la salida de jarturo/casmi26-medchem-probe version 1 a la competencia (sonda en solitario MEDCHEM).

Aprobacion: Arturo, 2026-12-06 ~00:50 UTC (5-dic ~19:50 hora de Peru): "Si, subela y enviala". Cubre un envio de la
version subida por push.py. Lectura fijada antes en PROTOCOL.txt (seccion 5).

Comprobaciones antes de enviar; cualquier fallo detiene sin enviar:
  * kernel_push_v1.lock existe y el recibo de la subida dice que se subio;
  * la version esta COMPLETE en Kaggle;
  * la salida descargada en output_v1/ tiene submission.csv valido (ids del test visible, <= 25 SMILES parseables) y
    probe_report.json con todas las comprobaciones de codigo y cache en True;
  * queda cupo hoy (>= 1);
  * submission_v1.lock no existe; se crea de forma exclusiva justo antes de enviar.
Luego corre `kaggle competitions submit ... -k jarturo/casmi26-medchem-probe -v 1 -f submission.csv -m ...`, escribe
submission_v1_receipt.txt y submission_ledger.json. Sin reintentos.
Uso (raiz del repo): .venv\\Scripts\\python.exe -I submissions\\medchem_probe_20261206\\submit.py [--check-only]
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLUG = 'jarturo/casmi26-medchem-probe'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
VERSION = 2  # la version 1 fallo al instalar RDKit sin producir salida (ver kernel_push_v1_receipt.txt y STATUS)
OUTDIR = HERE / f'output_v{VERSION}'
LOCK = HERE / f'submission_v{VERSION}.lock'
RECEIPT = HERE / f'submission_v{VERSION}_receipt.txt'
LEDGER = HERE / 'submission_ledger.json'
APPROVAL = ('Arturo, 2026-12-06 ~00:50 UTC (5-dic ~19:50 hora de Peru): "Si, subela y enviala" (pregunta: "Construyo la '
            'sonda en solitario solo CPU, la subo y hago 1 envio?"). Cubre un unico envio; se envia la version 2 porque la 1 '
            'fallo al instalar RDKit sin producir salida.')
MESSAGE = ('MEDCHEM solo probe v2 (diagnostic, not a pick): every list holds only our own medicinal-chemistry edit '
           'candidates (51 one-step edits of train parents ranked by [M+H]+ modified cosine >= 0.50, top 30 parents), '
           'methane elsewhere; no other source. Pre-registered: >= 0.010 opens an additive layer limited to enveda-180 '
           'parents; <= 0.003 closes the source.')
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


def checks():
    res = []

    def add(name, ok, detail):
        res.append(dict(check=name, ok=bool(ok), detail=detail))

    rec = HERE / f'kernel_push_v{VERSION}_receipt.txt'
    add('subida registrada', (HERE / f'kernel_push_v{VERSION}.lock').exists() and rec.exists()
        and 'successfully pushed' in rec.read_text(encoding='utf-8').lower(), rec.name)
    rc, out, _ = kaggle('kernels', 'status', SLUG)
    add('version COMPLETE en Kaggle', 'has status' in out and 'complete' in out.lower(), out.strip()[:200])
    sub_p, rep_p = OUTDIR / 'submission.csv', OUTDIR / 'probe_report.json'
    if sub_p.exists() and rep_p.exists():
        spec = importlib.util.spec_from_file_location('probe_kernel', HERE / 'kernel' / 'kernel.py')
        k = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(k)
        sub = pd.read_csv(sub_p)
        ids = list(dict.fromkeys(pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=['molecule_id']).molecule_id))
        try:
            add('submission.csv valido', True, json.dumps(k.validate(sub, ids)))
        except AssertionError as e:
            add('submission.csv valido', False, str(e))
        rep = json.loads(rep_p.read_text(encoding='utf-8'))['report']
        add('codigo y cache de Kaggle iguales a los locales', all(rep['checks'].values()), json.dumps(rep['checks']))
    else:
        add('salida descargada', False, f'falta {sub_p.name} o {rep_p.name} en {OUTDIR.name}')
    rc, out, _ = kaggle('competitions', 'submission-limits', COMP)
    m = re.search(r'Remaining today:\s*(\d+)', out)
    add('cupo de hoy', m is not None and int(m[1]) >= 1, out.replace('\n', ' | ')[:200])
    prev = sorted(p.name for p in HERE.glob('submission_v*.lock'))
    add('ningun envio previo de esta sonda (un envio por pedido)', not prev, ', '.join(prev) or 'ninguno')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    res = checks()
    for r in res:
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}")
    if any(not r['ok'] for r in res):
        print('STOP: fallo una comprobacion; no se envio nada.')
        return 2
    if a.check_only:
        print('CHECK-ONLY: todo pasa; sin lock ni envio.')
        return 0
    csv_sha = sha256(OUTDIR / 'submission.csv')
    k_sha = sha256(HERE / 'kernel' / 'kernel.py')
    t0 = now_utc()
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump(dict(attempt=f'kaggle competitions submit (version {VERSION})', slug=SLUG, created_utc=stamp(t0),
                       submission_csv_sha256=csv_sha, kernel_sha256=k_sha, approval=APPROVAL), fh, ensure_ascii=False,
                  indent=1)
    try:
        rc, out, cmd = kaggle('competitions', 'submit', COMP, '-k', SLUG, '-v', str(VERSION), '-f', 'submission.csv',
                              '-m', MESSAGE, timeout=600)
    except Exception as e:  # noqa: BLE001
        rc, out, cmd = -1, f'{type(e).__name__}: {e}', ['kaggle', '-W', 'competitions', 'submit', COMP]
    t1 = now_utc()
    s_rc, s_out, _ = kaggle('competitions', 'submissions', '-c', COMP)
    ok = rc == 0 and 'successfully submitted' in out.lower()
    ledger = dict(kernel=SLUG, version=VERSION, kernel_sha256=k_sha, submission_csv_sha256=csv_sha, approval=APPROVAL,
                  message=MESSAGE, attempt_utc=stamp(t0), command_rc=rc, command_output=out, submitted=ok,
                  reading_rule='PROTOCOL.txt seccion 5: >= 0.010 abre; <= 0.003 cierra; entre ambos inconcluso',
                  public_score=None)
    LEDGER.write_text(json.dumps(ledger, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    lines = [f'Envio de {SLUG} version {VERSION} (medchem_probe_20261206)', '', f'Aprobacion: {APPROVAL}',
             f'Intento: {stamp(t0)} -> fin del comando: {stamp(t1)}',
             f'Comando (raiz del repo): kaggle competitions submit {COMP} -k {SLUG} -v {VERSION} -f submission.csv -m "..."',
             f'Mensaje: {MESSAGE}', f'Codigo de salida: {rc}', 'Salida:', out, '',
             f'Envios leidos despues ({stamp(now_utc())}):', '\n'.join(s_out.splitlines()[:5]), '',
             f'submission.csv sha256 {csv_sha}', f'kernel.py sha256 {k_sha}', '', 'Comprobaciones previas:'] + [
        f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}" for r in res]
    RECEIPT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())

"""Un envio, una vez: envia a la competencia la salida de UNA version ya ejecutada del notebook integrado.

Protecciones (CLAUDE.md): consulta el cupo, exige estado COMPLETE, crea un candado exclusivo por notebook y version
(submit_attempt_<slug>_v<N>.lock: registra el INTENTO, no el exito) y anota el intento en submit_ledger.json antes de
llamar a Kaggle. Si el candado existe no envia: reconciliar con `kg.ps1 submissions` antes de cualquier reintento.

usage: .venv\\Scripts\\python.exe -I submissions\\hr_exactmass_0495\\submit_once.py --version N --message "..."
                                   --authorized-by "cita literal del pedido" [--kernel jarturo/casmi26-hr-exactmass-0495]
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KAGGLE = ROOT / '.venv' / 'Scripts' / 'kaggle.exe'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'


def run(*args):
    p = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, encoding='utf-8', errors='replace')
    out = '\n'.join(l for l in (p.stdout + p.stderr).splitlines() if 'outdated' not in l).strip()
    return p.returncode, out


def submit_via_api(kernel, version, message):
    """The same request the CLI sends, made in-process so that the BODY of an error answer can be recorded (the CLI
    only shows the status line). Headers are never printed: they carry the credentials."""
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kaggle_http_client import KaggleHttpClient
    seen = {}
    orig = KaggleHttpClient._prepare_response

    def patched(self, response_type, http_response):
        if http_response.status_code >= 400:
            seen['status'] = http_response.status_code
            seen['body'] = (http_response.text or '')[:1500]
        return orig(self, response_type, http_response)

    KaggleHttpClient._prepare_response = patched
    try:
        api = KaggleApi()
        api.authenticate()
        r = api.competition_submit_code('submission.csv', message, COMP, kernel, version, quiet=True)
        return 0, 'accepted: ' + str(getattr(r, 'message', r))[:400]
    except requests.exceptions.HTTPError as e:
        return 1, f"HTTP {seen.get('status')}: {str(e)[:200]} | body: {seen.get('body')}"
    except Exception as e:
        return 1, 'error: ' + repr(e)[:400]
    finally:
        KaggleHttpClient._prepare_response = orig


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', type=int, required=True)
    ap.add_argument('--message', required=True)
    ap.add_argument('--authorized-by', required=True)
    ap.add_argument('--kernel', default='jarturo/casmi26-hr-exactmass-0495')
    ap.add_argument('--notes', default='')
    ap.add_argument('--attempt', type=int, default=1, help='2 or more ONLY after the earlier attempt of this version was reconciled with Kaggle and created no submission')
    ap.add_argument('--api', action='store_true', help='send the request in-process to record the body of an error answer')
    ap.add_argument('--reconciled', default='', help='required with --attempt > 1: what was checked on Kaggle and when')
    a = ap.parse_args()
    slug = a.kernel.split('/')[-1]
    lock = HERE / f"submit_attempt_{slug}_v{a.version}.lock"
    if a.attempt > 1:                                        # the earlier lock stays as evidence; this attempt gets its own
        assert a.reconciled.strip(), '--attempt > 1 necesita --reconciled'
        prev = lock if a.attempt == 2 else HERE / f"submit_attempt_{slug}_v{a.version}_a{a.attempt - 1}.lock"
        assert prev.exists(), 'no hay candado del intento anterior'
        lock = HERE / f"submit_attempt_{slug}_v{a.version}_a{a.attempt}.lock"
    ledger_path = HERE / 'submit_ledger.json'
    ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.is_file() else []
    code, limits = run('competitions', 'submission-limits', COMP)
    print(limits)
    assert code == 0 and 'Remaining today: 0' not in limits, 'sin cupo o no se pudo leer el cupo'
    code, status = run('kernels', 'status', a.kernel)
    print(status)
    assert code == 0 and 'COMPLETE' in status, 'la version no esta COMPLETE'
    with open(lock, 'x', encoding='utf-8') as f:            # exclusive: a second call for this version stops here
        f.write(now() + '\n')
    entry = dict(utc=now(), kernel=a.kernel, version=a.version, kernel_status_before=status, limits_before=limits,
                 message=a.message, authorized_by=a.authorized_by, notes=a.notes, result=None)
    if a.attempt > 1:
        entry.update(attempt=a.attempt, reconciled=a.reconciled)
    ledger.append(entry)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding='utf-8')
    if a.api:
        code, out = submit_via_api(a.kernel, a.version, a.message)
    else:
        code, out = run('competitions', 'submit', COMP, '-k', a.kernel, '-v', str(a.version), '-f', 'submission.csv',
                        '-m', a.message)
    print(out)
    entry['submit_returncode'] = code
    entry['submit_output'] = out[-1800:] if a.api else out[-600:]
    entry['submitted_utc'] = now()
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding='utf-8')
    sys.exit(code)


if __name__ == '__main__':
    main()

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


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', type=int, required=True)
    ap.add_argument('--message', required=True)
    ap.add_argument('--authorized-by', required=True)
    ap.add_argument('--kernel', default='jarturo/casmi26-hr-exactmass-0495')
    ap.add_argument('--notes', default='')
    a = ap.parse_args()
    lock = HERE / f"submit_attempt_{a.kernel.split('/')[-1]}_v{a.version}.lock"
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
    ledger.append(entry)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding='utf-8')
    code, out = run('competitions', 'submit', COMP, '-k', a.kernel, '-v', str(a.version), '-f', 'submission.csv',
                    '-m', a.message)
    print(out)
    entry['submit_returncode'] = code
    entry['submit_output'] = out[-600:]
    entry['submitted_utc'] = now()
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding='utf-8')
    sys.exit(code)


if __name__ == '__main__':
    main()

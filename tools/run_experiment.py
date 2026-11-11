"""Lanzador reproducible de experimentos locales.

Uso (desde la raiz del proyecto, con el Python de .venv):

    .venv\\Scripts\\python.exe tools\\run_experiment.py <experimento> [opciones] [-- args del script]

Ejecuta experiments/<experimento>/<script> y deja en
experiments/<experimento>/runs/<run_id>/:

    run.json        parametros, semilla, hilos, commit, sha256 del script, versiones, tiempos, exit code
    execution.log   stdout+stderr completos
    metrics.json    copia de las metricas, si el script las escribio

y agrega una linea resumen a experiments/runs_ledger.jsonl.

El script recibe por variables de entorno: CASMI_SEED, CASMI_RUN_DIR, CASMI_PARAMS (JSON).
Puede escribir sus metricas en $CASMI_RUN_DIR/metrics.json o, como los experimentos
existentes, en results/metrics.json.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'experiments'
LEDGER = EXPERIMENTS / 'runs_ledger.jsonl'
LIMA = ZoneInfo('America/Lima')
PACKAGES = ['numpy', 'pandas', 'pyarrow', 'numba', 'rdkit', 'scikit-learn', 'torch']

TEMPLATE_RUN = '''"""{name}: describir la pregunta en PROTOCOL.txt antes de ejecutar."""
import json, os, random
from pathlib import Path
import numpy as np

SEED = int(os.environ.get('CASMI_SEED', '0'))
PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{{}}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
ROOT = Path(__file__).resolve().parents[2]
random.seed(SEED); np.random.seed(SEED)

metrics = {{}}
(RUN_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
'''

TEMPLATE_PROTOCOL = '''{name}
Pregunta:
Datos y particion:
Metrica primaria:
Criterio para aceptar / descartar:
Presupuesto (tiempo, CPU/GPU, Kaggle):
'''


def git(*args):
    exe = shutil.which('git')
    if not exe:
        return None
    r = subprocess.run([exe, *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def versions():
    from importlib import metadata
    out = {'python': platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def parse_params(items):
    params = {}
    for item in items:
        key, sep, value = item.partition('=')
        if not sep:
            raise SystemExit(f'--param espera clave=valor, recibio: {item}')
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    return params


def init(exp_dir, name):
    if exp_dir.exists():
        raise SystemExit(f'Ya existe {exp_dir}; no se sobrescribe.')
    exp_dir.mkdir(parents=True)
    (exp_dir / 'run.py').write_text(TEMPLATE_RUN.format(name=name), encoding='utf-8')
    (exp_dir / 'PROTOCOL.txt').write_text(TEMPLATE_PROTOCOL.format(name=name), encoding='utf-8')
    print(f'Creado {exp_dir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment', help='carpeta dentro de experiments/')
    ap.add_argument('--script', default='run.py')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1, help='hilos CPU (por defecto 1, como los experimentos previos)')
    ap.add_argument('--gpu', action='store_true', help='permite la GPU local (por defecto oculta)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--param', action='append', default=[], metavar='clave=valor')
    ap.add_argument('--init', action='store_true', help='crea el esqueleto del experimento y sale')
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]

    exp_dir = EXPERIMENTS / a.experiment
    if a.init:
        return init(exp_dir, a.experiment)
    script = exp_dir / a.script
    if not script.is_file():
        raise SystemExit(f'No existe {script}')

    start = datetime.now(timezone.utc)
    run_id = start.strftime('%Y%m%dT%H%M%SZ') + (f'_{a.tag}' if a.tag else '')
    run_dir = exp_dir / 'runs' / run_id
    run_dir.mkdir(parents=True)
    params = parse_params(a.param)

    env = dict(os.environ)
    env.update(CASMI_SEED=str(a.seed), PYTHONHASHSEED=str(a.seed), CASMI_RUN_DIR=str(run_dir),
               CASMI_PARAMS=json.dumps(params), PYTHONUTF8='1', PYTHONUNBUFFERED='1',
               NUMBA_CACHE_DIR=str(ROOT / '.numba_cache'))
    for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        env[k] = str(a.threads)
    if not a.gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''

    record = {
        'run_id': run_id, 'experiment': a.experiment, 'script': a.script, 'script_args': extra,
        'script_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
        'seed': a.seed, 'threads': a.threads, 'gpu': a.gpu, 'params': params,
        'start_utc': start.isoformat(timespec='seconds'),
        'start_peru': start.astimezone(LIMA).strftime('%Y-%m-%d %H:%M:%S'),
        'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain')),
        'interpreter': sys.executable, 'versions': versions(), 'status': 'RUNNING',
    }
    (run_dir / 'run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')

    t0 = time.time()
    with open(run_dir / 'execution.log', 'w', encoding='utf-8') as log:
        proc = subprocess.Popen([sys.executable, str(script), *extra], cwd=exp_dir, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace')
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        code = proc.wait()

    metrics = None
    own = run_dir / 'metrics.json'
    shared = exp_dir / 'results' / 'metrics.json'
    if own.is_file():
        metrics = json.loads(own.read_text(encoding='utf-8'))
    elif shared.is_file() and shared.stat().st_mtime >= t0:
        shutil.copy2(shared, own)
        metrics = json.loads(own.read_text(encoding='utf-8'))

    record.update(status='COMPLETE' if code == 0 else 'FAILED', exit_code=code,
                  elapsed_seconds=round(time.time() - t0, 1),
                  end_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  metrics_file='metrics.json' if metrics is not None else None)
    (run_dir / 'run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')

    summary = {k: record[k] for k in ['run_id', 'experiment', 'script', 'seed', 'params', 'status',
                                      'elapsed_seconds', 'git_commit', 'start_peru']}
    if isinstance(metrics, dict):
        summary['metrics'] = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}
    with open(LEDGER, 'a', encoding='utf-8') as f:
        f.write(json.dumps(summary, ensure_ascii=False) + '\n')

    print(f'\n[{record["status"]}] {run_dir.relative_to(ROOT)}  ({record["elapsed_seconds"]} s)')
    sys.exit(code)


if __name__ == '__main__':
    main()

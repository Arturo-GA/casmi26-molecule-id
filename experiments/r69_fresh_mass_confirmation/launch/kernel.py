"""Private single-origin Engine2 producer for the frozen R69 panel."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                  PYTHONHASHSEED='0', MPLBACKEND='Agg')
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path('/kaggle/working')
PIN = '05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'
LIMIT = 12600


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    start = time.monotonic()
    markers = [p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p) == PIN]
    assert len(markers) == 1, 'Expected one exact R69 payload'
    marker = markers[0]
    manifest = json.loads(marker.read_text())
    assert manifest['experiment'] == 'R69_FRESH_MASS_CONFIRMATION'
    assert manifest['stage'] == 'ENGINE2_PRODUCER' and manifest['n_queries'] == 40
    assert manifest['labels_uploaded'] is False
    payload = ROOT / 'r69_payload'
    payload.mkdir(exist_ok=False)
    for name, digest in manifest['files'].items():
        assert Path(name).name == name and sha(marker.parent / name) == digest, name
        shutil.copyfile(marker.parent / name, payload / name)
    shutil.copyfile(marker, payload / 'launch_manifest.json')
    os.environ['PYTHONPATH'] = str(payload) + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ.update(R69_PAYLOAD=str(payload), R68_PAYLOAD=str(payload),
                      R68_MASK_AUDIT_DIR=str(ROOT))
    fp_names = sorted(p.name for p in Path('/kaggle/input').rglob('fp_*.pt')
                      if 'casmi26-fp-models-v2' in str(p))
    assert fp_names == ['fp_merged_m1.pt', 'fp_single_s2.pt'], 'Public Engine2 FP model roster changed'
    log = ROOT / 'r69_engine2_producer.log'
    with log.open('w') as stream:
        process = subprocess.Popen(
            [sys.executable, '-u', str(payload / 'engine2_producer.py'), str(payload), '--root', str(ROOT)],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=os.environ.copy(), start_new_session=True)
        previous = ''
        try:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - start
                    if elapsed >= LIMIT:
                        raise TimeoutError('R69 producer hard limit210min; no automatic retry')
                    with log.open('rb') as handle:
                        handle.seek(0, 2)
                        handle.seek(max(0, handle.tell()-4000))
                        lines = handle.read().decode('utf-8', errors='replace').splitlines()
                    latest = ' | '.join(line[:350] for line in lines[-4:] if line.strip())
                    if latest != previous:
                        print('R69_PROGRESS producer', round(elapsed / 60, 1), latest, flush=True)
                        previous = latest
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    if code != 0:
        print(log.read_text(errors='replace')[-7000:], flush=True)
        raise RuntimeError('R69 producer exited ' + str(code))
    complete_path = ROOT / 'engine2_complete.json'
    complete = json.loads(complete_path.read_text())
    assert complete['status'] == 'COMPLETE_NEW_SINGLE_ORIGIN_ENGINE2'
    assert complete['n_queries'] == 40
    for name, digest in complete['files'].items():
        assert sha(ROOT / name) == digest, name
    complete['kernel_elapsed_seconds'] = time.monotonic() - start
    complete_path.write_text(json.dumps(complete, indent=2)+'\n')
    print('R69_ENGINE2_COMPLETE', json.dumps(complete), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        failure = dict(stage='ENGINE2_PRODUCER', error=traceback.format_exc())
        (ROOT / 'r69_failure.json').write_text(json.dumps(failure, indent=2))
        print(failure['error'], flush=True)
        raise

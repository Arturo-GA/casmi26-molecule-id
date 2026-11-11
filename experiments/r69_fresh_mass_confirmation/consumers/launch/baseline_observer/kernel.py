"""Private R69 full consumer. No submission API, retries or answer ledger."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', PYTHONHASHSEED='0', MPLBACKEND='Agg')
import hashlib, json, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
ROOT = Path('/kaggle/working')
PIN = '71b164e1a7ba3f05b186cba3b9573e4f31e98f1c84eabffa976fbbd71f1031dc'
ARM = 'baseline_observer'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    started = time.monotonic()
    matches = [p for p in Path('/kaggle/input').rglob('launch_manifest.json') if sha(p) == PIN]
    assert len(matches) == 1, 'Expected one pinned consumer payload'
    marker = matches[0]
    manifest = json.loads(marker.read_text())
    assert manifest['experiment'] == 'R69_FULL_MASS_CONFIRMATION'
    assert manifest['stage'] == 'PAIRED_FULL_CONSUMERS' and ARM in manifest['arms']
    assert manifest['n_queries'] == 40 and manifest['n_spectra'] == 137
    assert manifest['research_only'] and not manifest['submission']
    assert manifest['hard_timeout_seconds'] == 10800
    payload = ROOT / 'r69_consumer_payload'
    payload.mkdir(exist_ok=False)
    for name, digest in manifest['files'].items():
        assert Path(name).name == name and sha(marker.parent / name) == digest, name
        shutil.copyfile(marker.parent / name, payload / name)
    shutil.copyfile(marker, payload / 'launch_manifest.json')
    os.environ['PYTHONPATH'] = str(payload) + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ.update(R68_ARM=ARM, R68_PAYLOAD=str(payload), R68_MASK_AUDIT_DIR=str(ROOT))
    log = ROOT / 'r69_full_base.log'
    with log.open('w') as output:
        process = subprocess.Popen([sys.executable, '-u', str(payload / 'public_adapter.py'), str(payload)],
                                   cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                   env=os.environ.copy(), start_new_session=True)
        previous = ''
        try:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    if elapsed >= manifest['hard_timeout_seconds']:
                        raise TimeoutError('R69 consumer limit180min; no automatic retry')
                    with log.open('rb') as handle:
                        handle.seek(0,2)
                        size = handle.tell()
                        handle.seek(max(0,size-2400))
                        tail = handle.read().decode('utf-8', errors='replace')
                    lines = [s[:300] for s in tail.splitlines() if s.strip()]
                    latest = ' | '.join(lines[-3:])
                    if latest != previous:
                        print('R69_PROGRESS', ARM, round(elapsed/60,1), latest, flush=True)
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
        raise RuntimeError('Full pipeline exit '+str(code))
    # Legacy filenames are retained solely to preserve the audited adapter contract.
    target = ROOT / 'r68_complete.json'
    result = json.loads(target.read_text())
    assert result['status'] == 'COMPLETE_FULL0480_MASKED_ARM' and result['arm'] == ARM
    assert result['queries'] == 40
    for name, digest in result['files'].items():
        assert sha(ROOT / name) == digest, name
    result.update(elapsed_seconds=time.monotonic()-started, experiment='R69', research_only=True,
                  upstream_generation_provenance_complete=False)
    target.write_text(json.dumps(result, indent=2))
    print('R69_COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        error = traceback.format_exc()
        (ROOT / 'r69_failure.json').write_text(json.dumps(dict(arm=ARM, error=error), indent=2))
        print(error, flush=True)
        raise

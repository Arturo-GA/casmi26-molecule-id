"""Observe the one existing R61 run and preserve small diagnostics; never submit/push.

This is a bounded worker, not a recurring reminder. A missing second scorer can
leave reusable upstream exports. Do not rerun the expensive pipeline automatically.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = 'jarturo/casmi26-r61-full-base-masked-smoke'
DEADLINE = datetime(2026, 11, 5, 1, 40, tzinfo=timezone.utc)
FILES = (
    'r61_complete.json', 'r61_failure.json', 'r61_remote_preflight.json',
    'r61_runtime_integrity.json', 'r61_full_base.log',
    'r61_reference_main.json', 'r61_reference_engine2.json',
    'r61_candidate_context.json', 'v43_execution_receipt.json',
    'execution_receipt.json', 'frozen_run_info.json',
    'submission_baseline0465.csv', 'frozen_candidate_evidence.parquet',
    'effective_query_spectra.parquet', 'neural_candidate_features.parquet',
    'neural_public.parquet', 'neural_ours.parquet',
    'outsider_evidence.parquet', 'outsider_neural_features.parquet',
    'submission_pipeline.log', 'submission_neural.log',
    'outsiders.log', 'outsiders_neural.log',
    'spectral_parallax_report.json', 'merge_report.json',
)
PATTERN = r'^(?:' + '|'.join(re.escape(n) for n in FILES) + r')$'

def utc():
    return datetime.now(timezone.utc).isoformat()

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(p, value):
    tmp = p.with_name(p.name + '.monitor.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, p)

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def update(stage, remote_active, **fields):
    s = read(HERE / 'state.json')
    s.update(stage=stage, updated_utc=utc(), active_process=remote_active,
             monitor_pid=os.getpid(), monitor_active=True, **fields)
    save(HERE / 'state.json', s)
    p = ROOT / 'experiments/research_cycle_20261104.json'
    cycle = read(p)
    if cycle.get('current_experiment') != 'R61':
        return
    cycle.update(updated_utc=utc(), active_process=remote_active,
                 next_action='INSPECT_V1_UPSTREAM_EXPORTS_BEFORE_REPAIR_GPU_RUN')
    cycle['coordinator'] = dict(experiment='R61', script=str(Path(__file__).relative_to(ROOT)),
                               pid=os.getpid(), active=True, no_launch_or_submission=True)
    for e in cycle['experiments']:
        if e['id'] == 'R61':
            e['stage'] = stage
    if not remote_active:
        cycle['kaggle_resources']['active_gpu_kernel'] = None
    cycle['kaggle_resources']['last_verified_utc'] = utc()
    save(p, cycle)

def main():
    assert sha(HERE / 'launch/kernel.py') == read(HERE / 'GPU_BUILD.json')['kernel_sha256']
    assert not re.search(PATTERN, 'work/spec_mz.npy')
    assert not re.search(PATTERN, 'r61_payload/reference_identity_lookup.parquet')
    if '--check' in sys.argv:
        print('PASS: pinned v1 source; allowlist excludes large caches; no push/submission code')
        return
    with (HERE / 'monitor_v1.lock').open('x', encoding='utf-8') as f:
        json.dump(dict(pid=os.getpid(), utc=utc(), script_sha256=sha(Path(__file__))), f)
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = KaggleApi()
    api.authenticate()
    update('V1_MONITORING_INVALID_DEPENDENCY', True)
    last = None
    while datetime.now(timezone.utc) < DEADLINE:
        req = ApiGetKernelRequest()
        req.user_name, req.kernel_slug = REF.split('/')
        with api.build_kaggle_client() as client:
            meta = client.kernels.kernels_api_client.get_kernel(req).metadata
        assert meta.current_version_number == 1, 'Version changed; do not act on another run'
        response = api.kernels_status(REF)
        status = response.status.name
        save(HERE / 'monitor_v1_last_poll.json', dict(utc=utc(), version=1, status=status))
        if status != last:
            print(utc(), status, flush=True)
            last = status
        if status in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'):
            break
        assert status in ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED'), status
        time.sleep(60)
    else:
        raise TimeoutError('Bounded monitor deadline reached; no new work launched')
    assert shutil.disk_usage(ROOT).free >= 20 * (1 << 30), 'Local disk guard'
    output = HERE / 'output_v1'
    output.mkdir(exist_ok=False)
    paths, _ = api.kernels_output(REF, str(output), file_pattern=PATTERN, quiet=True, page_size=200)
    # Server output may omit files from a cancelled run. Never infer completion.
    inventory = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in output.iterdir() if p.is_file()}
    upstream = all((output / name).is_file() for name in (
        'execution_receipt.json', 'frozen_candidate_evidence.parquet',
        'effective_query_spectra.parquet', 'submission_baseline0465.csv',
        'r61_reference_main.json', 'r61_reference_engine2.json'))
    report = dict(utc=utc(), status='V1_TERMINAL_DIAGNOSTICS_DOWNLOADED',
                  kernel_status=status, kernel_version=1, files=inventory,
                  possible_reusable_upstream=upstream, upstream_reuse_validated=False,
                  full0480_result_valid=False, model_training=False,
                  successor_launched=False, competition_submission=False)
    save(HERE / 'V1_TERMINAL_RECONCILIATION.json', report)
    update('V1_TERMINAL_UPSTREAM_REVIEW_REQUIRED', False, kernel_terminal_status=status,
           possible_reusable_upstream=upstream, successor_launched=False)
    with (ROOT / 'experiments/STATUS.txt').open('a', encoding='utf-8') as f:
        f.write('\n' + utc() + ' R61v1 terminal ' + status + '; selected small diagnostics preserved in output_v1. '
                + 'Upstream exports present=' + str(upstream) + ', reuse NOT YET verified. '
                + 'No automatic rerun, no score promotion/submission. Exact second scorer v2 remains prepared.\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=2), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception:
        if '--check' not in sys.argv:
            save(HERE / 'monitor_v1_failure.json', dict(utc=utc(), error=traceback.format_exc(),
                                                       successor_launched=False))
        raise
    finally:
        if '--check' not in sys.argv and (HERE / 'monitor_v1.lock').exists():
            lock = read(HERE / 'monitor_v1.lock')
            if lock['pid'] == os.getpid():
                s = read(HERE / 'state.json')
                s.update(monitor_active=False, monitor_finished_utc=utc())
                save(HERE / 'state.json', s)
                p = ROOT / 'experiments/research_cycle_20261104.json'
                c = read(p)
                if c.get('coordinator', {}).get('pid') == os.getpid():
                    c['coordinator']['active'] = False
                    save(p, c)

"""Download only hash-committed R68 outputs, by exact official SDK file path.

Avoid listing the thousands of installed package files in Kaggle working output.
No evaluations, answers, launches, automatic retries, or full-output archives.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest

HERE = Path(__file__).resolve().parent
ARMS = {'baseline_observer': 'casmi26-r68-full-control',
        'mass_delta_only': 'casmi26-r68-full-mass-repair'}
MAX_FILE = 30 * 1024 * 1024


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    assert args.version == 3, 'Review source pins before another revision'
    folder = HERE / 'output_v3' / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    def fetch(name, expected=None):
        assert Path(name).name == name and name not in ('.', '..')
        target = folder / name
        if target.exists():
            if expected:
                assert sha(target) == expected, 'Existing artifact differs: ' + name
            return
        req = ApiDownloadKernelOutputRequest()
        req.owner_slug = 'jarturo'
        req.kernel_slug = ARMS[args.arm]
        req.version_number = args.version
        req.file_path = name
        with api.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.download_kernel_output(req)
        if not isinstance(response, requests.Response):
            response = requests.get(response.url, stream=True, timeout=90)
        response.raise_for_status()
        if response.headers.get('Content-Length'):
            assert int(response.headers['Content-Length']) <= MAX_FILE
        partial = folder / (name + '.part')
        size = 0
        digest = hashlib.sha256()
        with response, partial.open('wb') as handle:
            for chunk in response.iter_content(1 << 20):
                size += len(chunk)
                assert size <= MAX_FILE, 'Unexpectedly large committed artifact'
                digest.update(chunk)
                handle.write(chunk)
        if expected:
            assert digest.hexdigest() == expected, 'Remote artifact differs: ' + name
        partial.replace(target)
        print('HASH_OK' if expected else 'DOWNLOADED', name, size, flush=True)
        time.sleep(0.5)

    fetch('r68_complete.json')
    complete_path = folder / 'r68_complete.json'
    complete_sha = sha(complete_path)
    complete = json.loads(complete_path.read_text())
    assert complete['status'] == 'COMPLETE_FULL0480_MASKED_ARM'
    assert complete['arm'] == args.arm and complete['queries'] == 20
    assert not complete['labels_loaded'] and not complete['training'] and not complete['submission']
    for name, expected in complete['files'].items():
        fetch(name, expected)
    assert sha(complete_path) == complete_sha
    runtime = json.loads((folder / 'r68_runtime_audit.json').read_text())
    build = json.loads((HERE / 'revisions/v3/BUILD.json').read_text())
    assert runtime['payload_manifest_sha256'] == build['manifest_sha256']
    assert runtime['status'] == 'PASS_FULL0480_MASKED_INTEGRATION'
    receipt = dict(utc=datetime.now(timezone.utc).isoformat(), status='HASH_FROZEN_BEFORE_LABEL_JOIN',
                   arm=args.arm, notebook='jarturo/' + ARMS[args.arm], version=args.version,
                   complete_sha256=complete_sha, committed_files=complete['files'],
                   payload_manifest_sha256=build['manifest_sha256'], labels_loaded=False,
                   scientific_evaluation_done=False, elapsed_seconds=complete['elapsed_seconds'])
    (folder / 'OUTPUT_FREEZE.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print('FROZEN', complete_sha, 'files', len(complete['files']), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

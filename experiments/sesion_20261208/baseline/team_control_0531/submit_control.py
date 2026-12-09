"""Submit the pinned public control once and keep its official scoring receipt."""
import csv
import datetime as dt
from io import StringIO
import json
from pathlib import Path
import re
import time

from queue_control import CONTROL, EXPECTED, ROOT, cli


COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
MESSAGE = 'Paired control, byte-identical to sanpier CASMI26 0.531 neural rank-1 swap v1 (379153727), no team modifications.'
DEADLINE = dt.datetime(2026, 12, 14, 23, 59, tzinfo=dt.timezone.utc)


def official_row():
    code, response = cli('competitions', 'submissions', COMPETITION, '--csv', '--page-size', '200')
    if code:
        raise ConnectionError(response)
    reader = csv.DictReader(StringIO(response.replace('\r\r\n', '\n')))
    if 'description' not in (reader.fieldnames or []):
        raise ValueError('Kaggle submission history has unexpected fields')
    rows = [r for r in reader if r['description'] == MESSAGE]
    if len(rows) > 1:
        raise ValueError('Ambiguous control receipts')
    return rows[0] if rows else None


def save(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
    temp.replace(path)


def main():
    push_path = ROOT / 'push.json'
    lock = ROOT / 'submission_attempt.json'
    receipt = ROOT / 'official_result.json'
    last = None
    while dt.datetime.now(dt.timezone.utc) < DEADLINE:
        if push_path.exists():
            break
        time.sleep(45)
    else:
        return
    push = json.loads(push_path.read_bytes())
    if push['kernel'] != CONTROL or push['source_sha256'] != EXPECTED:
        raise ValueError('Unexpected control source')
    version = str(int(push['version']))
    while dt.datetime.now(dt.timezone.utc) < DEADLINE:
        try:
            row = official_row() if lock.exists() or receipt.exists() else None
            if row is not None:
                if row != last:
                    save(receipt, row)
                    print(row['ref'], row['status'], row['publicScore'], flush=True)
                    last = row
                if row['status'].split('.')[-1] in {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED'}:
                    return
            elif not lock.exists():
                code, state = cli('kernels', 'status', f'{CONTROL}/{version}')
                if code:
                    raise ConnectionError(state)
                if re.search(r'KernelWorkerStatus\.(ERROR|CANCELLED|CANCELED)', state):
                    raise RuntimeError(state)
                if 'KernelWorkerStatus.COMPLETE' in state and official_row() is None:
                    with lock.open('x', encoding='utf-8') as f:
                        json.dump(dict(kernel=CONTROL, version=version, message=MESSAGE,
                                       utc=dt.datetime.now(dt.timezone.utc).isoformat()), f)
                    code, response = cli('competitions', 'submit', COMPETITION, '-k', CONTROL,
                                         '-v', version, '-f', 'submission.csv', '-m', MESSAGE)
                    save(ROOT / 'submission_response.json', {'code':code, 'response':response})
                    print(response, flush=True)
                    if code:
                        raise RuntimeError('Review the Kaggle response and official list before retrying')
                elif 'KernelWorkerStatus.COMPLETE' in state:
                    row = official_row()
                    if row is not None:
                        save(receipt, row)
            elif time.time() - lock.stat().st_mtime > 600:
                raise RuntimeError('The accepted control attempt has no matching receipt in Kaggle history')
        except (ConnectionError, TimeoutError) as exc:
            print(f'Temporary Kaggle query failure: {exc}', flush=True)
        time.sleep(45)


if __name__ == '__main__':
    main()

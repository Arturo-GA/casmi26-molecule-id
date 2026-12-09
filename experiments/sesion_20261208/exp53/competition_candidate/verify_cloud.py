"""Verify version-1 visible smoke artifacts and the freshly queried daily quota."""

import csv
from datetime import datetime, timedelta, timezone
import json

from build import HERE, functions, read
from native import sha
from policy import read_lists


def verify():
    cloud = HERE / 'cloud'
    receipt = read(cloud / 'exp53_frnet_receipt.json')
    case = read(HERE / 'verification.json')
    seal = read(HERE / 'package_freeze.json')
    final = read(HERE / 'native/results.json')
    _, config = functions()
    assert seal['candidate_sha256'] == case['package_sha256'] and final['pooled_actual']['delta_mrr'] > 0
    assert receipt['mode'] == 'visible-smoke' and receipt['status'] == 'complete'
    assert receipt['rows'] == 400 and receipt['weights'] == case['checks']['visible']['weights']
    assert receipt['knowledge_sha256'] == config['knowledge_sha']
    assert receipt['input_sha256'] == receipt['output_sha256'] == sha(cloud / 'submission.csv')
    assert len(read_lists(cloud / 'submission.csv')) == 400
    assert len(receipt['probes']) == 6 and all(row['finite_scores'] == 3 and row['score_operations'] >= 3 for row in receipt['probes'])
    quota = cloud / 'submissions_before_exp53.csv'
    assert datetime.now(timezone.utc).timestamp() - quota.stat().st_mtime < 120
    now = datetime.now(timezone.utc)
    with quota.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    today = 0
    rolling = 0
    for row in rows:
        if not row.get('ref'):
            continue
        dt = datetime.fromisoformat(row['date']).replace(tzinfo=timezone.utc)
        today += dt.date() == now.date()
        rolling += now - timedelta(hours=24) <= dt <= now
        assert 'Exp53 native FRNet isolated' not in row.get('description', '')
    assert today < 5, 'No daily submission slot verified'
    record = {'version': 1, 'source_sha256': seal['candidate_sha256'], 'receipt_sha256': sha(cloud / 'exp53_frnet_receipt.json'),
              'source_csv_sha256': sha(cloud / 'submission.csv'), 'as_of_utc': now.isoformat(),
              'daily_limit': 5, 'known_today': today, 'known_rolling_24_hours': rolling, 'quota_receipt_sha256': sha(quota)}
    (cloud / 'verified_before_submit.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    verify()

"""Record the actual slot signals and independently verify the private Exp64 smoke."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from io import StringIO
from pathlib import Path
import json
import re
from subprocess import TimeoutExpired
import sys
from time import monotonic, sleep


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'baseline/team_control_0531'))
from queue_control import cli

SLUG = 'jarturo/casmi26-exp64-native-frnet-ice-tail'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
OFFICIAL_MESSAGE = 'Exp64 v1. Protected native FRNet head, ICEBERG and ISDB fallback, and compact consensus tail.'
KERNELS = ('jarturo/casmi26-0-531-native-frnet-head/1', 'jarturo/casmi26-0531-mist-isdb-two-vote/1')
OFFICIAL = (59547690,59557213)
DONE = {'COMPLETE','ERROR','CANCELLED','CANCELED'}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def fetch(task):
    try:
        code,response = cli(*task)
    except TimeoutExpired:
        return dict(exit=1,status=None,service_response='Kaggle request timed out')
    states = re.findall(r'(?:KernelWorkerStatus|SubmissionStatus)\.([A-Z_]+)',response)
    if not states:
        flat = re.search(r'^Status\s*:\s*([A-Z_]+)',response,re.M|re.I)
        states = [flat[1].upper()] if flat else []
    return dict(exit=code,status=states[0] if code==0 and states else None,service_response=response)


def slots():
    tasks = {name:('kernels','status',name) for name in KERNELS}
    tasks.update({str(ref):('competitions','submission',str(ref)) for ref in OFFICIAL})
    status_path = HERE/'slot_status.json'
    prior = read(status_path)['states'] if status_path.is_file() else {}
    terminal_at_start = {name for name,rec in prior.items() if rec['status'] in DONE}
    vals = prior.copy()
    due = dict.fromkeys(tasks,0.0)
    intervals = {name:60 if name in KERNELS else 300 for name in tasks}
    delay = intervals.copy()
    previous = None
    while True:
        ready = {name:task for name,task in tasks.items() if due[name]<=monotonic()}
        if ready:
            with ThreadPoolExecutor(max_workers=2) as executor:
                updates = dict(zip(ready,executor.map(fetch,ready.values()),strict=True))
            for name,record in updates.items():
                previous_record = vals.get(name,{})
                if record['status'] is None:
                    delay[name] = min(delay[name]*2,1200)
                    record['last_verified_status'] = previous_record.get('last_verified_status',previous_record.get('status'))
                else:
                    delay[name] = intervals[name]
                record['checked_utc'] = stamp()
                vals[name] = record
                due[name] = monotonic()+delay[name]
            save(status_path,dict(utc=stamp(),states=vals))
        states = {name:rec['status'] for name,rec in vals.items()}
        if states!=previous:
            print(stamp(),states,flush=True)
            previous = states
        if any(state in DONE and name not in terminal_at_start for name,state in states.items()):
            return
        sleep(min(max(min(due.values())-monotonic(),1),60))


def verify():
    pushed = read(HERE/'push.json')
    seal = read(HERE/'package_freeze.json')
    if pushed['kernel']!=SLUG or pushed['version']!=1 or pushed['notebook_sha256']!=seal['notebook']:
        raise ValueError('No matching push receipt for Exp64 v1')
    remote = HERE/'remote_v1'
    pulls = remote/'source'
    local = HERE/'kernel'
    metadata = read(pulls/'kernel-metadata.json')
    local_meta = read(local/'kernel-metadata.json')
    if not metadata['is_private'] or metadata['id']!=SLUG or metadata['enable_internet']:
        raise ValueError('The remote notebook is not the pinned private offline version')
    if sorted(metadata['dataset_sources'])!=sorted(local_meta['dataset_sources']):
        raise ValueError('The remote dataset mounts differ')
    source = read(pulls/metadata['code_file'])
    expected = read(local/local_meta['code_file'])
    actual_cells = [''.join(cell['source']).replace('\r\n','\n') for cell in source['cells']]
    expected_cells = [''.join(cell['source']).replace('\r\n','\n') for cell in expected['cells']]
    if actual_cells!=expected_cells or len(actual_cells)!=42:
        raise ValueError('The remote cell sources differ from the sealed notebook')
    report = read(remote/'exp64_receipt.json')
    parents = read(ROOT/'exp19/catalogue_cache/bank_full/bank.json')['source_catalogue']
    isdb = read(ROOT/'exp19/competition_candidate/build_receipt_head_tail_v2.json')['isdb_sha256']
    if (report['status']!='commit_smoke' or report['bank_sha256']!=seal['bank']
            or not report['complete_original_catalogue'] or report['missing_work'] or report['complete']!=report['selected']
            or report['selected']<=0 or report['isdb_sha256']!=isdb or report['parent_metadata_sha256']!=parents
            or report['official_base_sha256']!=report['official_output_sha256']
            or report['official_output_sha256']!=sha(remote/'submission.csv')
            or report['native_frnet_votes']!=report['native_frnet']['frnet_winners']
            or report['queries']!=report['native_frnet']['rows'] or report['native_frnet']['fragment_scored']<=0):
        raise ValueError('Visible Exp64 compact/FRNet smoke did not match its manifest')
    save(remote/'verified.json',dict(utc=stamp(),remote_version=1,notebook_sha256=seal['notebook'],
                                     visible_submission_sha256=sha(remote/'submission.csv'),
                                     receipt_sha256=sha(remote/'exp64_receipt.json'),observed=report))
    print('Exp64 private v1 verified',report['queries'],'queries,',report['complete'],'complete windows',flush=True)


def preflight_submission():
    verify()
    if (HERE/'submission_attempt.json').exists():
        raise RuntimeError('An Exp64 submission was already attempted')
    status,history = cli('competitions','submissions',COMPETITION,'--csv','--page-size','100')
    if status:
        raise ConnectionError(history)
    reader = csv.DictReader(StringIO(history.replace('\r\r\n','\n')))
    if not {'ref','description','status'} <= set(reader.fieldnames or ()):
        raise ValueError('Could not check official submission history')
    if any('exp64' in (row['description'] or '').lower() for row in reader):
        raise RuntimeError('An Exp64 submission is already in official history')
    status,quota = cli('competitions','submission-limits',COMPETITION)
    allowance = re.search(r'^Remaining today:\s*(\d+)',quota,re.M)
    if status or not allowance or int(allowance[1])<1:
        raise RuntimeError(f'No remaining daily slot verified: {quota}')
    save(HERE/'submission_preflight.json',dict(utc=stamp(),verified=sha(HERE/'remote_v1/verified.json'),quoted_quota=quota,
                                               remaining_today=int(allowance[1]),duplicate=False,message=OFFICIAL_MESSAGE))
    print('Verified official allowance:',allowance[1],flush=True)


if __name__=='__main__':
    {'slots':slots,'verify':verify,'preflight':preflight_submission}[sys.argv[1]]()

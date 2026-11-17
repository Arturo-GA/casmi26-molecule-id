"""Phase3B: concurrent, bounded reads of every selected SMILES byte span.

The complete planned byte charge is persisted before workers start. Workers
never mutate the ledger, choose ranges, print errors, or request a signed URL.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import time
CPU0=time.process_time(); WALL0=time.monotonic()
import concurrent.futures as cf
import hashlib
import io
import json
from pathlib import Path
import threading
import remote_reader as remote

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
C1=HERE.parent/'g0_canonical_feasibility_20261116'
SOURCE='casmi26-pubchem-tier/pc_smiles.npy'
TOTAL=5520120190; HEADER=128; ENTRIES=5520120062
OUTPUT_BYTES=27598766; REQUESTS=10011; WORKERS=8
MAX_CHUNK=4*1024**2; SAFETY_CPU=5.; BUDGET=1_000_000_000
REMOTE_PIN='96771ee446d47f1bb8fc186b93549ef85bb6a802adaab08c7f57021f892ffcf4'
TL=threading.local(); STOP=threading.Event()
SESSIONS=[]; SESSION_LOCK=threading.Lock()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def durable_json(path,value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as out:
        json.dump(value,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write('\n');out.flush();os.fsync(out.fileno())
    os.replace(tmp,path)

def validate_plan(plan):
    assert plan['version']==13 and plan['source_file']==SOURCE
    assert plan['source_total_bytes']==TOTAL
    intervals=plan['intervals']; assert len(intervals)==REQUESTS
    destination=0; previous=HEADER
    for n,r in enumerate(intervals):
        assert all(type(r[k]) is int for k in ('start','stop','destination_start','destination_stop'))
        a,b=r['start'],r['stop']; size=b-a
        assert HEADER<=a<b<=TOTAL and a>=previous and 0<size<=MAX_CHUNK
        assert r['destination_start']==destination and r['destination_stop']==destination+size
        previous=b; destination+=size
    assert destination==OUTPUT_BYTES==plan['expected_output_bytes']
    return intervals

def source_identity():
    summary=load(C1/'SUMMARY.json'); verification=load(C1/'VALIDATION.json')
    assert verification['status']=='PASS_METADATA_ONLY'
    assert remote.sha_file(C1/'SUMMARY.json')==verification['summary_sha256']
    assert remote.sha_file(C1/'PROBE.json')==summary['source_sha256']['PROBE.json']
    array=next(a for a in summary['arrays'] if a['file']==SOURCE)
    assert array['dtype']=='|u1' and array['shape']==[ENTRIES] and not array['fortran']
    assert array['data_offset']==HEADER and array['file_bytes']==TOTAL and array['mounted_head_tail_match']
    assert array['sha256_head_tail']=='52de5fd30a8206e93102cefd3b0bbcf76a312a2ac68d35b4bff18a5f494338dd'
    probes=[p for p in load(C1/'PROBE.json')['probes'] if p['file']==SOURCE]
    assert len(probes)==3 and all(p['status']==206 and p['etag']==array['etag'] for p in probes)
    generations={p['checksum_headers']['x-goog-generation'] for p in probes}
    assert len(generations)==1
    return dict(etag=array['etag'],generation=generations.pop(),
                previous_integrity_scope='C1 exact version13 metadata and head/tail SHA match mounted B*; no full-array hash verification')

def read_body(raw,size,record):
    """Read no more than the reserved payload plus one overrun sentinel."""
    blocks=[]; left=size; h=hashlib.sha256()
    while left:
        block=raw.read(min(64*1024,left),decode_content=False)
        if not block:raise RuntimeError('Short body')
        record['received_bytes']+=len(block)
        if len(block)>left:raise RuntimeError('Oversized read')
        blocks.append(block);h.update(block);left-=len(block)
    sentinel=raw.read(1,decode_content=False)
    record['received_bytes']+=len(sentinel)
    if sentinel:raise RuntimeError('Body overrun')
    record['sha256']=h.hexdigest()
    return b''.join(blocks)

def session():
    if not hasattr(TL,'session'):
        import requests
        s=requests.Session()
        # No automatic retries, redirects, proxy changes, or shared sessions.
        s.mount('https://',requests.adapters.HTTPAdapter(max_retries=0,pool_connections=1,pool_maxsize=1))
        TL.session=s
        with SESSION_LOCK:SESSIONS.append(s)
    return TL.session

def fetch(index,r,url,identity,previous_cpu):
    record={'request_index':index,'start':r['start'],'stop':r['stop'],
            'reserved_bytes':r['stop']-r['start']+1,'received_bytes':0,'status':'not_started'}
    if STOP.is_set():return record,None
    try:
        assert previous_cpu+time.process_time()-CPU0+SAFETY_CPU<1200,'CPU cap'
        record['status']='requested'
        headers={'Range':f"bytes={r['start']}-{r['stop']-1}",'Accept-Encoding':'identity','If-Match':identity['etag']}
        with session().get(url,headers=headers,stream=True,allow_redirects=False,timeout=(15,45)) as response:
            record.update(http_status=response.status_code,content_range=response.headers.get('Content-Range'),
                          content_length=response.headers.get('Content-Length'))
            checked=remote.check_headers(response.status_code,response.headers,r['start'],r['stop'],TOTAL,
                                         identity['etag'],identity['generation'])
            record.update(checked)
            data=read_body(response.raw,r['stop']-r['start'],record)
            record['status']='complete'
            return record,data
    except Exception as error:
        # Exception strings may contain signed URLs. Keep only the type.
        record.update(status='failed',error_type=type(error).__name__)
        STOP.set()
        return record,None

def signed_url():
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest,ApiGetDatasetRequest
    api=KaggleApi();api.authenticate()
    with api.build_kaggle_client() as client:
        request=ApiGetDatasetRequest();request.owner_slug='dmitriigluzdov';request.dataset_slug='casmi26-pubchem-popularity-prior'
        metadata=client.datasets.dataset_api_client.get_dataset(request)
        assert 13 in [v.version_number for v in metadata.versions]
        request=ApiDownloadDatasetRequest();request.owner_slug='dmitriigluzdov';request.dataset_slug='casmi26-pubchem-popularity-prior'
        request.dataset_version_number=13;request.file_name=SOURCE
        return client.datasets.dataset_api_client.download_dataset(request).request.url

def synthetic_tests():
    class Raw:
        def __init__(self,data):self.f=io.BytesIO(data);self.reads=0
        def read(self,n,decode_content=False):self.reads+=1;return self.f.read(n)
    record={'received_bytes':0};assert read_body(Raw(b'abc'),3,record)==b'abc'
    assert record['received_bytes']==3 and record['sha256']==hashlib.sha256(b'abc').hexdigest()
    for data in (b'ab',b'abcd'):
        r={'received_bytes':0}
        try:read_body(Raw(data),3,r)
        except RuntimeError:pass
        else:raise AssertionError('Truncation/overrun accepted')
        assert r['received_bytes']==len(data)
    assert remote.self_tests()['header_validation_and_200_refusal']
    return {'short_body_and_sentinel_refused':True,'exact_body_sha_verified':True,
            'status_range_encoding_etag_generation_checks_reused':True,'network_used':False}

def main():
    remote.limits.MEMORY_LIMIT=int(1.8*1024**3)
    resource_limits=remote.limits.resource_limits()
    assert remote.sha_file(HERE/'remote_reader.py')==REMOTE_PIN
    tests=synthetic_tests();remote.write_json(HERE/'PHASE3B_REMOTE_TESTS.json',tests)
    plan_path=DATA/'PHASE3B_PLAN.json';plan=load(plan_path);intervals=validate_plan(plan)
    plan_summary=load(HERE/'PHASE3B_PLAN_SUMMARY.json')
    assert plan_summary['plan_sha256']==remote.sha_file(plan_path)
    previous_cpu=plan_summary['measured_phase_cpu_seconds']
    assert previous_cpu>=58.265625
    identity=source_identity()
    prior_path=DATA/'PHASE3A_TRANSFER_LEDGER.json';prior_hash=remote.sha_file(prior_path);prior=load(prior_path)
    prior_receipt=load(DATA/'PHASE3A_DOWNLOAD.json')
    assert prior_hash==prior_receipt['transfer_ledger_sha256']
    assert prior['dataset']==remote.DATASET and prior['version']==13 and prior['status']=='COMPLETE_SELECTED_OFFSETS_ONLY'
    assert prior['phase_received_body_bytes']==prior_receipt['phase_received_body_bytes']==749107885
    assert prior['phase_charged_body_bytes']==prior_receipt['phase_charged_body_bytes']==749114602
    charge=OUTPUT_BYTES+REQUESTS
    assert prior['phase_charged_body_bytes']+charge<=BUDGET
    body=DATA/'selected_smiles.bin';partial=DATA/'selected_smiles.bin.part'
    ledger_path=DATA/'PHASE3B_TRANSFER_LEDGER.json';events_path=DATA/'PHASE3B_TRANSFER_EVENTS.jsonl'
    receipt_path=DATA/'PHASE3B_DOWNLOAD.json';freeze_path=DATA/'PHASE3B_DOWNLOAD_FREEZE.json'
    assert all(not p.exists() for p in (body,partial,ledger_path,events_path,receipt_path,freeze_path)), 'Existing attempt requires explicit recovery'
    tracked=('download_smiles.py','remote_reader.py','PHASE3B_PROTOCOL.txt','PHASE3B_PLAN_SUMMARY.json',
             'make_smiles_plan.py','AMENDMENT_CPU_02_PHASE3B.txt','ROW_CENSUS.json','OFFSETS_VERIFIED.json','PHASE3A_DOWNLOAD_SUMMARY.json')
    freeze={'dataset':remote.DATASET,'version':13,'before_any_selected_smiles_body':True,
            'source_sha256':{name:remote.sha_file(HERE/name) for name in tracked},
            'private_plan_sha256':remote.sha_file(plan_path),'inherited_ledger_sha256':prior_hash,
            'source_identity':identity,'c1_probe_sha256':remote.sha_file(C1/'PROBE.json'),
            'c1_summary_sha256':remote.sha_file(C1/'SUMMARY.json'),
            'max_workers':WORKERS,'max_chunk_bytes':MAX_CHUNK,'phase_body_budget_bytes':BUDGET,
            'prior_phase_cpu_seconds':previous_cpu,'unmeasured_cpu_reserve_seconds':SAFETY_CPU,
            'scope':'all selected SMILES bytes only; no chemistry, canonicalization, mass, fingerprints or target identities'}
    lock=HERE/'REMOTE_READER.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as out:out.write(str(os.getpid()))
    ledger={'dataset':remote.DATASET,'version':13,'source_file':SOURCE,'source_total_bytes':TOTAL,
            'source_identity':identity,'private_plan_sha256':remote.sha_file(plan_path),
            'parent_ledger_sha256':prior_hash,'parent_ledger_path':'data/PHASE3A_TRANSFER_LEDGER.json',
            'initial_received_body_bytes':prior['phase_received_body_bytes'],
            'initial_charged_body_bytes':prior['phase_charged_body_bytes'],
            'reserved_all_requests':REQUESTS,'reserved_new_bytes':charge,
            'reservation_policy':'All planned payloads plus one sentinel each are charged durably before any worker; unused reservations are not reclaimed.',
            'phase_charged_body_bytes':prior['phase_charged_body_bytes']+charge,
            'phase_received_body_bytes':prior['phase_received_body_bytes'],'new_received_body_bytes':0,
            'requests_complete':0,'requests_failed':0,'requests_not_started':0,'requests_submitted':0,
            'received_bytes_accounting_complete':True,'status':'RESERVED_BEFORE_NETWORK'}
    failure=None
    def resources():
        return {'cpu_seconds_process':time.process_time()-CPU0,'prior_phase_cpu_seconds':previous_cpu,
                'total_phase_cpu_seconds':previous_cpu+time.process_time()-CPU0,
                'unmeasured_cpu_reserve_seconds':SAFETY_CPU,'wall_seconds_process':time.monotonic()-WALL0,
                **remote.limits.memory(),**resource_limits}
    def guard():
        assert previous_cpu+time.process_time()-CPU0+SAFETY_CPU<1200,'Cumulative CPU limit'
        assert remote.limits.memory()['peak_working_set_bytes']<int(1.8*1024**3)
    def snapshot(status):
        ledger['status']=status;ledger['resources']=resources()
        durable_json(ledger_path,ledger)
        remote.write_json(HERE/'PHASE3B_PROGRESS.json',{
            'status':status,'requests_complete':ledger['requests_complete'],'planned_requests':REQUESTS,
            'requests_failed':ledger['requests_failed'],'new_received_body_bytes':ledger['new_received_body_bytes'],
            'phase_received_body_bytes':ledger['phase_received_body_bytes'],
            'phase_charged_body_bytes':ledger['phase_charged_body_bytes'],'resources':ledger['resources']})
    try:
        durable_json(freeze_path,freeze)
        # The complete cost is committed in one O(N)-size plan and one O(1)
        # reservation snapshot, before URL acquisition or any body request.
        snapshot('RESERVED_BEFORE_NETWORK');guard();url=signed_url()
        with partial.open('x+b') as out,events_path.open('x',encoding='utf-8',newline='\n') as events:
            out.truncate(OUTPUT_BYTES)
            with cf.ThreadPoolExecutor(max_workers=WORKERS,thread_name_prefix='smiles') as pool:
                pending={};next_index=0;completed=0;last_reported=0
                def submit_one():
                    nonlocal next_index
                    n=next_index;next_index+=1
                    pending[pool.submit(fetch,n,intervals[n],url,identity,previous_cpu)]=n
                    ledger['requests_submitted']+=1
                for _ in range(min(WORKERS,len(intervals))):submit_one()
                while pending:
                    done,_=cf.wait(pending,timeout=1,return_when=cf.FIRST_COMPLETED)
                    try:guard()
                    except Exception as error:
                        STOP.set();failure=type(error).__name__
                    for future in done:
                        n=pending.pop(future)
                        try:record,data=future.result()
                        except Exception as error:
                            STOP.set();failure=type(error).__name__
                            ledger['received_bytes_accounting_complete']=False
                            record={'request_index':n,'status':'unknown_worker_failure','received_bytes':0,'error_type':type(error).__name__}
                            data=None
                        ledger['new_received_body_bytes']+=record['received_bytes']
                        ledger['phase_received_body_bytes']+=record['received_bytes']
                        if record['status']=='complete':
                            assert data is not None and len(data)==intervals[n]['stop']-intervals[n]['start']
                            out.seek(intervals[n]['destination_start']);out.write(data)
                            ledger['requests_complete']+=1
                        elif record['status']=='not_started':ledger['requests_not_started']+=1
                        else:ledger['requests_failed']+=1;STOP.set();failure=record.get('error_type','RequestFailure')
                        events.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n');events.flush()
                        completed+=1
                        if not STOP.is_set() and next_index<len(intervals):submit_one()
                    if completed-last_reported>=100:
                        last_reported=completed
                        snapshot('DOWNLOADING' if not STOP.is_set() else 'DRAINING_STOPPED_REQUESTS')
                        print(json.dumps({'requests_complete':ledger['requests_complete'],'planned_requests':REQUESTS,
                                          'new_received_body_bytes':ledger['new_received_body_bytes']}),flush=True)
                out.flush();os.fsync(out.fileno());events.flush();os.fsync(events.fileno())
        if STOP.is_set() or ledger['requests_complete']!=REQUESTS:
            raise RuntimeError('Incomplete SMILES; no downstream census')
        guard()
        assert ledger['new_received_body_bytes']==OUTPUT_BYTES
        assert partial.stat().st_size==OUTPUT_BYTES and remote.sha_file(prior_path)==prior_hash
        for name,digest in freeze['source_sha256'].items():assert remote.sha_file(HERE/name)==digest,'Frozen source changed'
        assert remote.sha_file(plan_path)==freeze['private_plan_sha256']
        os.replace(partial,body)
        receipt={'status':'COMPLETE_SELECTED_SMILES_ONLY','dataset':remote.DATASET,'version':13,
                 'output_path':'data/selected_smiles.bin','file_bytes':OUTPUT_BYTES,'observed_sha256':remote.sha_file(body),
                 'plan_sha256':remote.sha_file(plan_path),'freeze_sha256':remote.sha_file(freeze_path),
                 'source_file':SOURCE,'source_total_bytes':TOTAL,'source_identity':identity,
                 'requests_complete':REQUESTS,'transfer_events_sha256':remote.sha_file(events_path),
                 'phase_received_body_bytes':ledger['phase_received_body_bytes'],
                 'phase_charged_body_bytes':ledger['phase_charged_body_bytes'],
                 'new_received_body_bytes':OUTPUT_BYTES,'new_charged_body_bytes':charge,
                 'resources':resources(),'full_container_hash_verified':False,
                 'integrity_scope':'All planned exact206 ranges; stable C1-pinned ETag/generation; per-range and concatenated observed SHA only.',
                 'smiles_read':True,'smiles_decoded':False,'canonicalization_performed':False,'fingerprints_read':False,'mass_read':False,'G0_passed':False}
        snapshot('COMPLETE_SELECTED_SMILES_ONLY')
        receipt['transfer_ledger_sha256']=remote.sha_file(ledger_path)
        durable_json(receipt_path,receipt)
        public={k:receipt[k] for k in ('status','dataset','version','file_bytes','observed_sha256','plan_sha256',
                'requests_complete','phase_received_body_bytes','phase_charged_body_bytes','new_received_body_bytes',
                'new_charged_body_bytes','resources','full_container_hash_verified','smiles_read','smiles_decoded','canonicalization_performed','fingerprints_read','mass_read','G0_passed')}
        public['private_receipt_sha256']=remote.sha_file(receipt_path)
        remote.write_json(HERE/'PHASE3B_DOWNLOAD_SUMMARY.json',public)
        print(json.dumps({k:public[k] for k in ('status','requests_complete','new_received_body_bytes','phase_charged_body_bytes','resources')}),flush=True)
    except Exception as error:
        STOP.set();ledger['error_type']=failure or type(error).__name__
        ledger['received_bytes_accounting_complete']=False
        ledger['phase_received_body_bytes_is_lower_bound']=True
        snapshot('STOPPED_PRESERVE_PRIVATE_ATTEMPT')
        raise RuntimeError('SMILES-byte attempt stopped; private reservations/events/cache preserved') from None
    finally:
        for s in SESSIONS:s.close()
        if lock.exists():lock.unlink()

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,'detail':'See private SMILES-byte ledger; no URL or coordinate printed.'}),flush=True)
        raise SystemExit(1)

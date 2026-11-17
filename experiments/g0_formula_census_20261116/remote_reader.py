"""Version-pinned, byte-bounded reads of explicitly approved annotation ranges.

Never imports the public fingerprint loader, interprets chemistry, or opens
targets. Signed URLs live only in memory. The CLI reads only the dictionary.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PLAN=ROOT/'experiments/g0_canonical_feasibility_20261116/FORMULA_RANGE_PLAN.json'
DATASET='dmitriigluzdov/casmi26-pubchem-popularity-prior';VERSION=13
BUDGET=1_000_000_000;CHUNK=4*1024**2;READ_BLOCK=64*1024
CPU0=time.process_time();WALL0=time.monotonic()
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def safe_child(base,path):
    candidate=(Path(base)/path).resolve()
    if not candidate.is_relative_to(Path(base).resolve()):raise ValueError('Destination escapes phase workspace')
    return candidate

def check_headers(status,headers,start,stop,total,expected_etag=None,expected_generation=None):
    """Must run before touching a response body, including for HTTP200."""
    if status!=206:raise ValueError('HTTP Range not honored; body refused')
    if headers.get('Content-Range')!=f'bytes {start}-{stop-1}/{total}':raise ValueError('Content-Range mismatch')
    if int(headers.get('Content-Length','-1'))!=stop-start:raise ValueError('Content-Length mismatch')
    if headers.get('Content-Encoding','identity')!='identity':raise ValueError('Encoded body refused')
    etag=headers.get('ETag')
    if not etag or etag.startswith('W/'):raise ValueError('Strong ETag required')
    if expected_etag is not None and etag!=expected_etag:raise ValueError('ETag changed')
    generation=headers.get('x-goog-generation')
    if expected_generation is not None and generation!=expected_generation:raise ValueError('Object generation changed')
    return {'etag':etag,'generation':generation,'server_checksums':headers.get('x-goog-hash')}

def validate_spec(spec,plan,allowed_columns):
    required=('file','start','stop','expected_total_bytes','column')
    if any(k not in spec for k in required):raise ValueError('Incomplete range specification')
    if spec['column'] not in allowed_columns:raise ValueError('Column is not authorized for this stage')
    file=spec['file'];start=spec['start'];stop=spec['stop']
    if type(start) is not int or type(stop) is not int or not 0<=start<stop:raise ValueError('Invalid half-open range')
    if file not in plan['containers'] or spec['expected_total_bytes']!=plan['containers'][file]['bytes']:raise ValueError('Container size mismatch')
    spans=[r for r in plan['ranges'] if r['column']==spec['column'] and r['container']==file]
    if not any(r['byte_start']<=start<stop<=r['byte_end_exclusive'] for r in spans):
        raise ValueError('Range is outside the approved raw annotation column')

class RemoteReader:
    def __init__(self,allowed_columns=('formula_dictionary',)):
        self.allowed_columns=tuple(allowed_columns)
        if not set(self.allowed_columns)<={'formula_dictionary','formula_ids','status'}:raise ValueError('Unsupported column')
        self.plan=json.loads(PLAN.read_text());self.plan_sha256=sha_file(PLAN)
        assert self.plan['status']=='METADATA_GEOMETRY_PASS_NO_ARRAYS_READ'
        self.code_sha256=sha_file(Path(__file__));self.protocol_sha256=sha_file(HERE/'PROTOCOL.txt')
        self.ledger_path=HERE/'TRANSFER_LEDGER.json';self.lock=HERE/'REMOTE_READER.lock'
        self.ledger=None;self.session=None;self.client_context=None;self.client=None;self.urls={};self.closed=False
        descriptor=os.open(self.lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        with os.fdopen(descriptor,'w') as f:f.write(str(os.getpid()))
        try:
            if self.ledger_path.exists():
                self.ledger=json.loads(self.ledger_path.read_text())
                assert self.ledger['dataset']==DATASET and self.ledger['version']==VERSION and self.ledger['budget_bytes']==BUDGET
                assert self.ledger['plan_sha256']==self.plan_sha256
            else:
                self.ledger={'dataset':DATASET,'version':VERSION,'budget_bytes':BUDGET,'charged_body_bytes':0,'received_body_bytes':0,
                    'objects':{},'requests':[],'plan_sha256':self.plan_sha256,'created_utc':limits.utc()}
            self.flush()
        except Exception:
            self.close();raise
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):
        if self.closed:return
        self.closed=True
        if self.session is not None:self.session.close()
        if self.client_context is not None:self.client_context.__exit__(None,None,None)
        if self.lock.exists():self.lock.unlink()
    def guard(self):
        assert time.process_time()-CPU0<1190,'Phase CPU ceiling approached'
        memory=limits.memory();assert memory['peak_working_set_bytes']<int(1.8*1024**3)
        assert self.ledger['charged_body_bytes']<=BUDGET
    def flush(self):
        if self.ledger is not None:write_json(self.ledger_path,self.ledger)
    def connect(self):
        if self.client is not None:return
        import requests
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        api=KaggleApi();api.authenticate();self.client_context=api.build_kaggle_client();self.client=self.client_context.__enter__()
        request=ApiGetDatasetRequest();request.owner_slug='dmitriigluzdov';request.dataset_slug='casmi26-pubchem-popularity-prior'
        metadata=self.client.datasets.dataset_api_client.get_dataset(request)
        assert VERSION in [v.version_number for v in metadata.versions],'Pinned version not available'
        self.ledger['dataset_id']=metadata.id;self.ledger['current_version_at_connection']=metadata.current_version_number
        self.session=requests.Session();self.flush()
    def url(self,file):
        if file not in self.urls:
            from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
            request=ApiDownloadDatasetRequest();request.owner_slug='dmitriigluzdov';request.dataset_slug='casmi26-pubchem-popularity-prior'
            request.dataset_version_number=VERSION;request.file_name=file
            self.urls[file]=self.client.datasets.dataset_api_client.download_dataset(request).request.url
        return self.urls[file]
    def chunk(self,spec,start,stop,out,whole_hash):
        # Reserve a full chunk + overrun sentinel before any request. Failed
        # requests remain charged, conservatively covering unreturned bytes.
        reserve=stop-start+1
        if self.ledger['charged_body_bytes']+reserve>BUDGET:raise RuntimeError('Phase transfer budget would be exceeded')
        self.ledger['charged_body_bytes']+=reserve
        record={'file':spec['file'],'start':start,'stop':stop,'column':spec['column'],'reserved_bytes':reserve,
                'received_bytes':0,'status':'reserved','utc':limits.utc()}
        self.ledger['requests'].append(record);self.flush();self.guard()
        previous=self.ledger['objects'].get(spec['file'],{})
        headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'}
        if previous.get('etag'):headers['If-Match']=previous['etag']
        local_hash=hashlib.sha256()
        try:
            with self.session.get(self.url(spec['file']),headers=headers,stream=True,allow_redirects=False,timeout=(15,45)) as response:
                record['http_status']=response.status_code
                record['content_range']=response.headers.get('Content-Range');record['content_length']=response.headers.get('Content-Length')
                identity=check_headers(response.status_code,response.headers,start,stop,spec['expected_total_bytes'],previous.get('etag'),previous.get('generation'))
                record.update(identity)
                if not previous:self.ledger['objects'][spec['file']]=identity
                self.flush();left=stop-start
                while left:
                    block=response.raw.read(min(READ_BLOCK,left),decode_content=False)
                    if not block:raise RuntimeError('Short ranged body')
                    left-=len(block);record['received_bytes']+=len(block);self.ledger['received_body_bytes']+=len(block)
                    out.write(block);local_hash.update(block);whole_hash.update(block)
                sentinel=response.raw.read(1,decode_content=False)
                if sentinel:
                    record['received_bytes']+=len(sentinel);self.ledger['received_body_bytes']+=len(sentinel)
                    raise RuntimeError('Ranged body overrun')
                record.update(status='complete',sha256=local_hash.hexdigest())
                self.flush();self.guard()
        except Exception as error:
            record.update(status='failed',error_type=type(error).__name__)
            # Error strings from HTTP clients can include signed URLs. Do not persist them.
            self.flush();raise RuntimeError('Range request stopped; see sanitized transfer ledger') from None
    def read_ranges(self,specs,destination,receipt_name,expected_output_bytes):
        specs=[dict(s) for s in specs]
        for spec in specs:validate_spec(spec,self.plan,self.allowed_columns)
        if sum(s['stop']-s['start'] for s in specs)!=expected_output_bytes:raise ValueError('Consolidated range size mismatch')
        target=safe_child(HERE,destination);receipt_path=safe_child(HERE,receipt_name)
        target.parent.mkdir(parents=True,exist_ok=True);partial=target.with_name(target.name+'.part')
        if target.exists() and receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
            assert receipt['dataset']==DATASET and receipt['version']==VERSION and receipt['ranges']==specs
            assert receipt['plan_sha256']==self.plan_sha256 and target.stat().st_size==expected_output_bytes
            assert sha_file(target)==receipt['observed_sha256'],'Cached range hash differs'
            return dict(receipt,reused_cache=True)
        if target.exists() or partial.exists() or receipt_path.exists():raise RuntimeError('Existing incomplete output requires explicit technical review')
        self.connect();first_request=len(self.ledger['requests']);h=hashlib.sha256()
        try:
            with partial.open('xb') as out:
                for spec in specs:
                    for start in range(spec['start'],spec['stop'],CHUNK):
                        self.chunk(spec,start,min(start+CHUNK,spec['stop']),out,h)
            assert partial.stat().st_size==expected_output_bytes
            os.replace(partial,target)
            assert sha_file(Path(__file__))==self.code_sha256 and sha_file(HERE/'PROTOCOL.txt')==self.protocol_sha256,'Code/protocol changed during transfer'
            receipt={'dataset':DATASET,'version':VERSION,'ranges':specs,'output_path':str(target.relative_to(HERE)),
                'file_bytes':expected_output_bytes,'observed_sha256':h.hexdigest(),'published_range_sha256':None,
                'full_container_hash_verified':False,'integrity_scope':'Exact206 ranges under pinned version and stable ETag/generation; observed range SHA256 only, not full-container verification.',
                'plan_sha256':self.plan_sha256,'objects':self.ledger['objects'],
                'request_indices':list(range(first_request,len(self.ledger['requests']))),'transfer_ledger_sha256':sha_file(self.ledger_path),
                'phase_received_body_bytes':self.ledger['received_body_bytes'],'phase_charged_body_bytes':self.ledger['charged_body_bytes'],
                'code_sha256':self.code_sha256,'protocol_sha256':self.protocol_sha256,
                'resources':{'cpu_seconds_process':time.process_time()-CPU0,'wall_seconds_process':time.monotonic()-WALL0,**limits.memory()},
                'target_rows_read':0,'fingerprint_payload_read':False,'completed_utc':limits.utc()}
            write_json(receipt_path,receipt);return receipt
        except Exception as error:
            self.ledger['last_output_failure']={'output_path':str(target.relative_to(HERE)),'error_type':type(error).__name__}
            self.flush();raise RuntimeError('Output incomplete; partial bytes and ledger preserved') from None

def self_tests():
    headers={'Content-Range':'bytes 10-19/100','Content-Length':'10','ETag':'"a"','x-goog-generation':'1'}
    assert check_headers(206,headers,10,20,100)['etag']=='"a"'
    bad=[(200,headers,10,20,100,None,None),(206,headers,11,21,100,None,None),
         (206,dict(headers,**{'Content-Length':'11'}),10,20,100,None,None),
         (206,headers,10,20,100,'"b"',None),(206,headers,10,20,100,None,'2')]
    for args in bad:
        try:check_headers(*args)
        except ValueError:pass
        else:raise AssertionError('Invalid response was accepted')
    plan=json.loads(PLAN.read_text());r=next(r for r in plan['ranges'] if r['column']=='formula_dictionary')
    spec={'file':r['container'],'start':r['byte_start'],'stop':r['byte_end_exclusive'],
          'column':r['column'],'expected_total_bytes':plan['containers'][r['container']]['bytes']}
    validate_spec(spec,plan,('formula_dictionary',))
    for invalid in (dict(spec,start=0),dict(spec,column='words'),dict(spec,stop=spec['stop']+1)):
        try:validate_spec(invalid,plan,('formula_dictionary',))
        except ValueError:pass
        else:raise AssertionError('Unauthorized bytes were accepted')
    return {'header_validation_and_200_refusal':True,'etag_generation_changes_refused':True,
            'whitelist_blocks_fingerprint_and_overrun_ranges':True,'network_used':False}

def main():
    limits.MEMORY_LIMIT=int(1.8*1024**3);limits.resource_limits()
    assert (HERE/'PROTOCOL.txt').is_file(),'Protocol must exist before execution'
    checks=self_tests();write_json(HERE/'REMOTE_TESTS.json',checks)
    freeze={'code_sha256':sha_file(Path(__file__)),'protocol_sha256':sha_file(HERE/'PROTOCOL.txt'),'plan_sha256':sha_file(PLAN),
            'stage':'dictionary_only_before_body','dataset':DATASET,'version':VERSION,'phase_body_budget_bytes':BUDGET,
            'allowed_columns':['formula_dictionary']}
    if (HERE/'REMOTE_FREEZE.json').exists():assert json.loads((HERE/'REMOTE_FREEZE.json').read_text())==freeze,'Frozen reader differs; explicit technical review required'
    else:write_json(HERE/'REMOTE_FREEZE.json',freeze)
    plan=json.loads(PLAN.read_text());r=next(r for r in plan['ranges'] if r['column']=='formula_dictionary')
    specs=[{'file':r['container'],'start':r['byte_start'],'stop':r['byte_end_exclusive'],'column':'formula_dictionary',
            'expected_total_bytes':plan['containers'][r['container']]['bytes']}]
    with RemoteReader(('formula_dictionary',)) as reader:
        receipt=reader.read_ranges(specs,'data/dictionary.bin','DICTIONARY_DOWNLOAD.json',r['bytes'])
    print(json.dumps({k:receipt[k] for k in ('file_bytes','observed_sha256','phase_received_body_bytes','phase_charged_body_bytes','resources')}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,'detail':'See sanitized ledger/partial files; no URL printed.'}),flush=True)
        raise SystemExit(1)

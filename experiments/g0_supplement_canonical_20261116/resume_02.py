"""Fixed suffix only, preserving both previous caches; graceful pause supported."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[k]='1'
import time
CPU0,WALL0=time.process_time(),time.monotonic()
import collections as C
import hashlib,json,re,signal,sys
import curate as original
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=original.HERE;ROOT=original.ROOT;OLD=original.OLD
sha,load=original.sha,original.load
PENDING={'delta':(33431,36303),'growth':(0,11177)}
FIELDS=('examined_rows','metric_unknown_rows','published_unknown_rows','derived_raw_unknown_rows',
        'published_vs_raw_discrepancy_rows','published_vs_metric_discrepancy_rows',
        'conservative_target_matching_rows','OK','EMPTY_UNKNOWN','METRIC_UNKNOWN','DECODE_UNKNOWN','EXCEPTION_UNKNOWN')
PAUSE=False
def pause_signal(signum,frame):
    global PAUSE
    PAUSE=True
def save(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(temp,path)
def update_counts(c,r):
    pub,raw,mk=r['published'],r['derived_raw'],r['direct_metric']
    c['examined_rows']+=1;c[r['state']]+=1
    c['metric_unknown_rows']+=mk is None;c['published_unknown_rows']+=pub is None;c['derived_raw_unknown_rows']+=raw is None
    c['published_vs_raw_discrepancy_rows']+=bool(pub and raw and pub!=raw)
    c['published_vs_metric_discrepancy_rows']+=bool(pub and mk and pub!=mk)
    c['conservative_target_matching_rows']+=r['conservative_target_hit']

def main():
    assert len(sys.argv)==2 and re.fullmatch('[0-9a-f]{32}',sys.argv[1]),'Use launch_resume02.ps1'
    nonce=sys.argv[1];pid=os.getpid()
    signal.signal(signal.SIGINT,pause_signal)
    if hasattr(signal,'SIGBREAK'):signal.signal(signal.SIGBREAK,pause_signal)
    save(HERE/'data/RESUME_02_WORKER_READY.json',{'pid':pid,'nonce':nonce})
    deadline=time.monotonic()+20
    while True:
        if (HERE/'data/RESUME_02_WORKER_ACK.json').exists():
            try:ack=load(HERE/'data/RESUME_02_WORKER_ACK.json')
            except (json.JSONDecodeError,OSError):ack=None
            if ack and ack.get('pid')==pid and ack.get('nonce')==nonce:break
        assert time.monotonic()<deadline,'Launcher handshake timed out before source values'
        time.sleep(.05)
    assert original.__version__=='2026.03.3'
    assert sha(ROOT/'tools/metric_key.py')==original.HELPER_SHA and sha(original.TARGET)==original.TARGET_SHA
    base=load(HERE/'SUMMARY.json');validation=load(HERE/'VALIDATION.json');oldfreeze=load(HERE/'FREEZE.json')
    pause=load(HERE/'RESUME_01_PAUSE_RECEIPT.json');bound=load(HERE/'RESUME_01_CPU_BOUND.json')
    checkpoint=load(HERE/'data/RESUME_01_CHECKPOINT.json');freeze1=load(HERE/'RESUME_01_FREEZE.json')
    assert validation['status']=='PASS_ARTIFACT_AUDIT' and validation['summary_sha256']==sha(HERE/'SUMMARY.json')
    assert validation['resources']['total_phase_cpu_seconds']==591.375
    assert pause['total_persisted_rows']==33431 and pause['remaining_rows']==14049
    assert bound['worker_cpu_conservative_upper_bound_seconds']==589 and bound['remaining_new_phase_cpu_lower_bound_seconds']>=3000
    assert bound['pause_receipt_sha256']==sha(HERE/'RESUME_01_PAUSE_RECEIPT.json')
    assert pause['private_checkpoint_sha256']==sha(HERE/'data/RESUME_01_CHECKPOINT.json')
    assert checkpoint['next_rows']=={'delta':33431,'growth':0}
    assert sha(HERE/'curate.py')==oldfreeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==oldfreeze['protocol_sha256']
    for name,digest in freeze1['original_artifact_sha256'].items():assert sha(HERE/name)==digest
    for rel,digest in oldfreeze['inputs'].items():assert sha(ROOT/rel)==digest
    assert sha(HERE/'resume_01.py')==freeze1['code_sha256']==pause['resume_source_sha256']
    assert sha(HERE/'data/source_alias_audit_resume01.jsonl')==pause['source_log_sha256']
    pinned_names=tuple(freeze1['original_artifact_sha256'])+('resume_01.py','RESUME_01_FREEZE.json','RESUME_01_PAUSE_RECEIPT.json',
                  'RESUME_01_CPU_BOUND.json','data/RESUME_01_CHECKPOINT.json','data/source_alias_audit_resume01.jsonl')
    pins={name:sha(HERE/name) for name in pinned_names}
    assert not (HERE/'RESUME_02_FREEZE.json').exists()
    frozen={'before_source_values':True,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'RESUME_02_PROTOCOL.txt'),
            'launcher_sha256':sha(HERE/'launch_resume02.ps1'),'original_artifact_sha256':pins,
            'inputs_sha256':oldfreeze['inputs'],'cached_rows':33431,'pending_rows':14049,
            'cpu_limit_seconds':3000,'historical_measured_cpu_seconds':591.375,'resume01_cpu_upper_bound_seconds':589,
            'resume01_unmeasured_reserve_seconds':5,'rdkit':original.__version__,'resource_controls':original.RESOURCE_CONTROLS}
    save(HERE/'RESUME_02_FREEZE.json',frozen)
    targets=pq.read_table(HERE/'data/target_membership_supplement_canonical.parquet',use_threads=False).to_pylist()
    assert len(targets)==20
    for k in ('raw_key14','local_metric_key14'):
        assert len({r[k] for r in targets})==20 and all(original.valid(r[k]) for r in targets)
    tokens={r[k] for r in targets for k in ('raw_key14','local_metric_key14')}
    aliases={s:{k:set() for k in ('published','derived_raw','direct_metric')} for s in PENDING}
    cached_counts={s:C.Counter({k:0 for k in FIELDS}) for s in PENDING}
    cache_files=('data/source_alias_audit.jsonl','data/source_alias_audit_resume01.jsonl')
    per_cache=[]
    for filename in cache_files:
        count=0
        with (HERE/filename).open(encoding='utf-8') as f:
            for line in f:
                assert line.endswith('\n');r=json.loads(line);s=r['source']
                assert r['source_row']==cached_counts[s]['examined_rows']
                for kind in aliases[s]:
                    value=r[kind];assert value is None or original.valid(value)
                    if value:aliases[s][kind].add(value)
                assert r['conservative_target_hit']==bool(tokens&{r[k] for k in aliases[s] if r[k]})
                update_counts(cached_counts[s],r);count+=1
        per_cache.append(count)
    assert per_cache==[31567,1864]
    assert cached_counts['delta']['examined_rows']==33431 and cached_counts['growth']['examined_rows']==0
    outpath=HERE/'data/source_alias_audit_resume02.jsonl';digest=hashlib.sha256()
    incremental={};combined={};new_rows=0;stop_reason=None
    progress_next={s:start for s,(start,_) in PENDING.items()}
    with outpath.open('x',encoding='utf-8',buffering=1,newline='\n') as stream:
        def checkpoint_now(source,next_row):
            stream.flush();os.fsync(stream.fileno())
            progress_next[source]=next_row
            p={'new_examined_rows':new_rows,'next_rows':dict(progress_next),'prefix_sha256':digest.hexdigest(),
               'cached_rows':33431,'total_persisted_rows':33431+new_rows,'remaining_rows':14049-new_rows,
               'new_cpu_seconds':time.process_time()-CPU0,'stop_reason':stop_reason}
            save(HERE/'data/RESUME_02_PROGRESS.json',p)
        for source,(start,stop) in PENDING.items():
            keys=np.load(OLD/f'{source}_pc_ik14.npy',mmap_mode='r',allow_pickle=False)
            off=np.load(HERE/'data'/f'{source}_pc_off.npy',mmap_mode='r',allow_pickle=False)
            blob=np.load(HERE/'data'/f'{source}_pc_smiles.npy',mmap_mode='r',allow_pickle=False)
            assert keys.dtype==np.dtype('S14') and keys.shape==(stop,)
            assert off.dtype.str in ('<i8','<u8') and off.shape==(stop+1,)
            assert blob.dtype==np.dtype('u1') and blob.ndim==1
            assert int(off[0])==0 and int(off[-1])==len(blob) and np.all(off[1:]>=off[:-1])
            counts=C.Counter({k:0 for k in FIELDS});counts['source_rows_pending']=stop-start
            next_row=start
            for i in range(start,stop):
                original.limits.memory()
                if stop_reason or PAUSE or (HERE/'data/RESUME_02_PAUSE_REQUEST.json').exists() or time.process_time()-CPU0>=2980:
                    if stop_reason is None:stop_reason='CPU_SOFT_GUARD' if time.process_time()-CPU0>=2980 else 'PAUSE_REQUEST'
                    break
                published=original.token_or_none(keys[i]);raw=None;metric=None;state='OK'
                b=bytes(blob[int(off[i]):int(off[i+1])])
                try:
                    text=b.decode('ascii')
                    if not text:state='EMPTY_UNKNOWN'
                    else:
                        raw=original.plain_key(text);metric=original.metric_key(text)
                        if not original.valid(metric):metric=None;state='METRIC_UNKNOWN'
                        if not original.valid(raw):raw=None
                except UnicodeDecodeError:state='DECODE_UNKNOWN'
                except Exception:state='EXCEPTION_UNKNOWN'
                values={'published':published,'derived_raw':raw,'direct_metric':metric}
                for kind,value in values.items():
                    if value:aliases[source][kind].add(value)
                r={'source':source,'source_row':i,'text_sha256':hashlib.sha256(b).hexdigest(),**values,
                   'state':state,'conservative_target_hit':bool(tokens&{v for v in values.values() if v})}
                update_counts(counts,r)
                line=json.dumps(r,separators=(',',':'))+'\n';stream.write(line);digest.update(line.encode())
                new_rows+=1;next_row=i+1
                if new_rows%100==0:
                    checkpoint_now(source,next_row)
                    print(json.dumps({'phase':'B6_resume02','new_rows':new_rows,'required_new_rows':14049,
                                      'cpu_seconds':round(time.process_time()-CPU0,3)}),flush=True)
            checkpoint_now(source,next_row)
            counts['unexamined_unknown_rows']=stop-next_row
            assert counts['examined_rows']+counts['unexamined_unknown_rows']==stop-start
            c={k:cached_counts[source][k]+counts[k] for k in FIELDS}
            c.update(source_rows=stop,unexamined_unknown_rows=counts['unexamined_unknown_rows'],direct_metric_distinct=len(aliases[source]['direct_metric']))
            assert c['examined_rows']+c['unexamined_unknown_rows']==stop
            incremental[source]=dict(counts);combined[source]=c
            del keys,off,blob
    assert sha(outpath)==digest.hexdigest()
    outputs=[]
    for target in targets:
        r={k:target[k] for k in ('raw_key14','local_metric_key14')};toks=set(r.values())
        for s in PENDING:
            for tn,tc in (('raw','raw_key14'),('metric','local_metric_key14')):
                for kind,values in aliases[s].items():r[f'{s}_{tn}_vs_{kind}']=r[tc] in values
            r[f'{s}_canonical_match']=r['local_metric_key14'] in aliases[s]['direct_metric']
            r[f'{s}_conservative_alias_match']=any(toks&values for values in aliases[s].values())
        r['canonical_match']=any(r[f'{s}_canonical_match'] for s in PENDING)
        r['conservative_alias_match']=any(r[f'{s}_conservative_alias_match'] for s in PENDING)
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=sum(c['metric_unknown_rows']+c['unexamined_unknown_rows'] for c in combined.values())
        r['T_Bstar_status']='UNKNOWN';outputs.append(r)
    targetout=HERE/'data/target_membership_supplement_canonical_resume02.parquet'
    pq.write_table(pa.Table.from_pylist(outputs),targetout,compression='zstd')
    for name,d in pins.items():assert sha(HERE/name)==d
    assert sha(__file__)==frozen['code_sha256'] and sha(HERE/'RESUME_02_PROTOCOL.txt')==frozen['protocol_sha256']
    cpu=time.process_time()-CPU0;assert cpu<3000
    result={'status':'COMPLETE_SUPPLEMENT_CENSUS_G0_NOT_PASSED' if new_rows==14049 else 'INCOMPLETE_SUFFIX_UNKNOWN_G0_NOT_PASSED',
      'stop_reason':stop_reason,'source_rows':47480,'cached_rows_reused':33431,'cached_rows_recanonicalized':0,
      'new_examined_rows':new_rows,'examined_rows':33431+new_rows,'unexamined_unknown_rows':14049-new_rows,
      'source_counts':combined,'incremental_source_counts':incremental,'target_identities':20,
      'target_counts':{k:sum(r[k] for r in outputs) for k in outputs[0] if isinstance(outputs[0][k],bool)},
      'G0_passed':False,'T_Bstar_unknown_identities':20,'C_T_L_global_absence_certified':False,'new_download_bytes':0,
      'source_audit_sha256':sha(outpath),'target_output_sha256':sha(targetout),'freeze_sha256':sha(HERE/'RESUME_02_FREEZE.json'),
      'resources':{'worker_cpu_seconds':cpu,'historical_measured_cpu_seconds':591.375,'resume01_cpu_upper_bound_seconds':589,
                   'resume01_unmeasured_reserve_seconds':5,'wall_seconds':time.monotonic()-WALL0,
                   **original.limits.memory(),**original.RESOURCE_CONTROLS,'gpu_hours':0,'cloud_usd':0}}
    save(HERE/'RESUME_02_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,'detail':'Private line-buffered checkpoint retained.'}),flush=True)
        raise SystemExit(1)

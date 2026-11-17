"""Continue only the fixed unexamined suffix; never recanonicalize cache rows."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[key]='1'
import time
CPU0,WALL0=time.process_time(),time.monotonic()
import collections as C
import copy,json,hashlib
from pathlib import Path
import curate as original
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=original.HERE;ROOT=original.ROOT;OLD=original.OLD
sha,load,save=original.sha,original.load,original.save
PENDING={'delta':(31567,36303),'growth':(0,11177)}
HISTORY_CPU=591.375
COUNTERS=('examined_rows','metric_unknown_rows','published_unknown_rows','derived_raw_unknown_rows',
          'published_vs_raw_discrepancy_rows','published_vs_metric_discrepancy_rows',
          'conservative_target_matching_rows','OK','EMPTY_UNKNOWN','METRIC_UNKNOWN','DECODE_UNKNOWN','EXCEPTION_UNKNOWN')

def main():
    assert original.__version__=='2026.03.3'
    base=load(HERE/'SUMMARY.json');validation=load(HERE/'VALIDATION.json');oldfreeze=load(HERE/'FREEZE.json')
    assert base['status']=='CPU_CENSORED_PARTIAL_G0_NOT_PASSED'
    assert base['examined_rows']==31567 and base['unexamined_unknown_rows']==15913
    assert validation['status']=='PASS_ARTIFACT_AUDIT' and validation['summary_sha256']==sha(HERE/'SUMMARY.json')
    assert validation['resources']['total_phase_cpu_seconds']==HISTORY_CPU
    assert sha(HERE/'curate.py')==oldfreeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==oldfreeze['protocol_sha256']
    assert sha(ROOT/'tools/metric_key.py')==original.HELPER_SHA
    assert sha(original.TARGET)==original.TARGET_SHA
    for rel,digest in oldfreeze['inputs'].items():assert sha(ROOT/rel)==digest
    original_files=('PROTOCOL.txt','curate.py','FREEZE.json','SUMMARY.json','VALIDATION.json','RESULTS.txt',
                    'data/source_alias_audit.jsonl','data/target_membership_supplement_canonical.parquet')
    original_pins={name:sha(HERE/name) for name in original_files}
    assert original_pins['data/source_alias_audit.jsonl']==base['source_audit_sha256']
    assert original_pins['data/target_membership_supplement_canonical.parquet']==base['target_output_sha256']
    for s,(start,stop) in PENDING.items():
        assert base['source_counts'][s]['examined_rows']==start
        assert base['source_counts'][s]['unexamined_unknown_rows']==stop-start
    freeze={'phase':'before_new_pending_rows','amendment_sha256':sha(HERE/'AMENDMENT_CPU_01.txt'),
            'code_sha256':sha(__file__),'original_artifact_sha256':original_pins,
            'inputs_sha256':oldfreeze['inputs'],'pending_counts':{s:stop-start for s,(start,stop) in PENDING.items()},
            'historical_cpu_seconds':HISTORY_CPU,'new_cpu_limit_seconds':3600,'new_downloads':0,
            'rdkit':original.__version__,'metric_helper_sha256':original.HELPER_SHA}
    assert not (HERE/'RESUME_01_FREEZE.json').exists()
    save(HERE/'RESUME_01_FREEZE.json',freeze)
    targets=pq.read_table(HERE/'data/target_membership_supplement_canonical.parquet').to_pylist()
    assert len(targets)==20
    for key in ('raw_key14','local_metric_key14'):
        assert len({t[key] for t in targets})==20 and all(original.valid(t[key]) for t in targets)
    aliases={s:{kind:set() for kind in ('published','derived_raw','direct_metric')} for s in PENDING}
    cached=C.Counter()
    for line in (HERE/'data/source_alias_audit.jsonl').open(encoding='utf-8'):
        r=json.loads(line);s=r['source'];assert r['source_row']==cached[s];cached[s]+=1
        for kind in aliases[s]:
            value=r[kind];assert value is None or original.valid(value)
            if value:aliases[s][kind].add(value)
    assert sum(cached.values())==31567 and cached['delta']==31567 and cached['growth']==0
    all_counts={};incremental={};stopped=False;new_rows=0;new_matches=0
    outpath=HERE/'data/source_alias_audit_resume01.jsonl'
    with outpath.open('x',encoding='utf-8') as stream:
        for source,(start,stop) in PENDING.items():
            keys=np.load(OLD/f'{source}_pc_ik14.npy',mmap_mode='r',allow_pickle=False)
            off=np.load(HERE/'data'/f'{source}_pc_off.npy',mmap_mode='r',allow_pickle=False)
            blob=np.load(HERE/'data'/f'{source}_pc_smiles.npy',mmap_mode='r',allow_pickle=False)
            assert keys.dtype==np.dtype('S14') and keys.shape==(stop,)
            assert off.dtype.str in ('<i8','<u8') and off.shape==(stop+1,)
            assert blob.dtype==np.dtype('u1') and blob.ndim==1
            assert int(off[0])==0 and int(off[-1])==len(blob) and np.all(off[1:]>=off[:-1])
            counts=C.Counter({k:0 for k in COUNTERS});counts['source_rows_pending']=stop-start
            counts['unexamined_unknown_rows']=0
            for i in range(start,stop):
                memory=original.limits.memory();assert memory['peak_working_set_bytes']<512*1024**2
                if stopped or time.process_time()-CPU0>=3590:
                    stopped=True;counts['unexamined_unknown_rows']=stop-i;break
                published=original.token_or_none(keys[i]);raw=None;metric=None;state='OK'
                b=bytes(blob[int(off[i]):int(off[i+1])]);text_sha=hashlib.sha256(b).hexdigest()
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
                counts['examined_rows']+=1;counts[state]+=1
                counts['metric_unknown_rows']+=metric is None
                counts['published_unknown_rows']+=published is None
                counts['derived_raw_unknown_rows']+=raw is None
                counts['published_vs_raw_discrepancy_rows']+=bool(published and raw and published!=raw)
                counts['published_vs_metric_discrepancy_rows']+=bool(published and metric and published!=metric)
                hit=any({r['raw_key14'],r['local_metric_key14']}&{v for v in values.values() if v} for r in targets)
                new_matches+=hit;counts['conservative_target_matching_rows']+=hit
                stream.write(json.dumps({'source':source,'source_row':i,'text_sha256':text_sha,
                             **values,'state':state,'conservative_target_hit':hit},separators=(',',':'))+'\n')
                new_rows+=1
                if new_rows%1000==0:
                    stream.flush()
                    save(HERE/'data/RESUME_01_PROGRESS.json',{'new_examined_rows':new_rows,'source':source,
                         'source_row':i,'new_phase_cpu_seconds':time.process_time()-CPU0})
                    print(json.dumps({'phase':'supplement_resume01','new_examined_rows':new_rows,
                                      'new_phase_cpu_seconds':round(time.process_time()-CPU0,3)}),flush=True)
            assert counts['examined_rows']+counts['unexamined_unknown_rows']==stop-start
            combined={k:base['source_counts'][source].get(k,0)+counts.get(k,0) for k in COUNTERS}
            combined.update(source_rows=stop,unexamined_unknown_rows=counts['unexamined_unknown_rows'],
                            direct_metric_distinct=len(aliases[source]['direct_metric']))
            assert combined['examined_rows']+combined['unexamined_unknown_rows']==stop
            incremental[source]=dict(counts);all_counts[source]=combined
            del keys,off,blob
    outputs=[]
    for target in targets:
        r={k:target[k] for k in ('raw_key14','local_metric_key14')};tokens=set(r.values())
        for source in PENDING:
            for target_name,target_col in (('raw','raw_key14'),('metric','local_metric_key14')):
                for source_name,values in aliases[source].items():r[f'{source}_{target_name}_vs_{source_name}']=r[target_col] in values
            r[f'{source}_canonical_match']=r['local_metric_key14'] in aliases[source]['direct_metric']
            r[f'{source}_conservative_alias_match']=any(tokens&values for values in aliases[source].values())
        r['canonical_match']=any(r[f'{s}_canonical_match'] for s in PENDING)
        r['conservative_alias_match']=any(r[f'{s}_conservative_alias_match'] for s in PENDING)
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=sum(v['metric_unknown_rows']+v['unexamined_unknown_rows'] for v in all_counts.values())
        r['T_Bstar_status']='UNKNOWN';outputs.append(r)
    targetout=HERE/'data/target_membership_supplement_canonical_resume01.parquet'
    pq.write_table(pa.Table.from_pylist(outputs),targetout,compression='zstd')
    counts={key:sum(r[key] for r in outputs) for key in outputs[0] if isinstance(outputs[0][key],bool)}
    for name,digest in original_pins.items():assert sha(HERE/name)==digest
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'AMENDMENT_CPU_01.txt')==freeze['amendment_sha256']
    cpu=time.process_time()-CPU0;assert cpu<3600
    result={'status':'COMPLETE_SUPPLEMENT_CENSUS_G0_NOT_PASSED' if not stopped else 'CPU_CENSORED_RESUME_G0_NOT_PASSED',
            'source_rows':47480,'cached_rows_reused':31567,'cached_rows_recanonicalized':0,
            'new_examined_rows':new_rows,'examined_rows':31567+new_rows,'unexamined_unknown_rows':15913-new_rows,
            'source_counts':all_counts,'incremental_source_counts':incremental,'target_identities':20,
            'target_counts':counts,'new_conservative_target_matching_rows':new_matches,
            'conservative_target_matching_rows':base['conservative_target_matching_rows']+new_matches,
            'new_download_bytes':0,'G0_passed':False,'C_T_L_global_absence_certified':False,'T_Bstar_unknown_identities':20,
            'freeze_sha256':sha(HERE/'RESUME_01_FREEZE.json'),'source_audit_resume_sha256':sha(outpath),
            'source_audit_original_sha256':base['source_audit_sha256'],'target_output_sha256':sha(targetout),
            'resources':{'historical_cpu_seconds':HISTORY_CPU,'new_phase_cpu_seconds':cpu,
                         'total_historical_plus_new_cpu_seconds':HISTORY_CPU+cpu,'wall_seconds':time.monotonic()-WALL0,
                         **original.limits.memory(),**original.RESOURCE_CONTROLS,'gpu_hours':0,'cloud_usd':0},
            'limits':['Original capped stage preserved unchanged; only fixed remaining rows canonicalized.',
                      'Two supplements only; no claim about main index alignment or hidden model training.']}
    save(HERE/'RESUME_01_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,
                         'detail':'Private continuation progress retained; no identities printed.'}),flush=True)
        raise SystemExit(1)

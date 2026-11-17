"""Audit the immutable original/resume01 cache plus resume02, without chemistry."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[k]='1'
import time
CPU0,WALL0=time.process_time(),time.monotonic()
import collections as C
import hashlib,json,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/g0_supplement_canonical_20261116'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROLS=limits.resource_limits()
import pyarrow.parquet as pq
STATES=('OK','EMPTY_UNKNOWN','METRIC_UNKNOWN','DECODE_UNKNOWN','EXCEPTION_UNKNOWN')
FIELDS=('examined_rows','metric_unknown_rows','published_unknown_rows','derived_raw_unknown_rows',
        'published_vs_raw_discrepancy_rows','published_vs_metric_discrepancy_rows','conservative_target_matching_rows')+STATES
TOKEN=re.compile(r'[A-Z]{14}\Z');CAP=0.


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,value):
    assert not Path(path).exists(),'Preserve audit'
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def guard():
    assert time.process_time()-CPU0<CAP,'Audit CPU exhausted'
    return limits.memory()


def main():
    global CAP
    path=SRC/'RESUME_02_SUMMARY.json';launchpath=SRC/'data/RESUME_02_LAUNCH_RECEIPT.json'
    assert path.exists() and launchpath.exists(),'Wait for closed run'
    summary,launch,freeze=load(path),load(launchpath),load(SRC/'RESUME_02_FREEZE.json')
    assert launch['child_exit_code']==0 and launch['stop_reason'] is None
    prior=float(launch['total_new_cpu_seconds']);CAP=min(60.,3000-prior-5.)
    assert CAP>2.,'Insufficient CPU margin for artifact audit'
    assert abs(prior-sum(launch[k] for k in ('worker_cpu_seconds','redirector_cpu_seconds','supervisor_cpu_seconds')))<1e-9
    assert summary['resources']['historical_measured_cpu_seconds']==freeze['historical_measured_cpu_seconds']==591.375
    assert summary['resources']['resume01_cpu_upper_bound_seconds']==freeze['resume01_cpu_upper_bound_seconds']==589
    assert summary['resources']['resume01_unmeasured_reserve_seconds']==freeze['resume01_unmeasured_reserve_seconds']==5
    assert 589+5+prior<3600
    assert summary['resources']['worker_cpu_seconds']<=launch['worker_cpu_seconds']+0.1
    assert launch['cpu_limit_seconds']==freeze['cpu_limit_seconds']==3000
    assert launch['observed_peak_working_set_bytes']<512*1024**2
    assert launch['worker_nonce_handshake_verified']
    ready,ack=load(SRC/'data/RESUME_02_WORKER_READY.json'),load(SRC/'data/RESUME_02_WORKER_ACK.json')
    assert ready==ack and ready['pid']==launch['worker_pid']
    assert re.fullmatch('[0-9a-f]{32}',ready['nonce'])
    assert launch['mask']>0 and launch['mask']&(launch['mask']-1)==0 and launch['mask']&4==0
    assert 1<<freeze['resource_controls']['logical_cpu']==launch['mask']
    assert freeze['resource_controls']['process_memory_limit_bytes']==512*1024**2
    assert sha(SRC/'resume_02.py')==freeze['code_sha256']==launch['worker_sha256']
    assert sha(SRC/'launch_resume02.ps1')==freeze['launcher_sha256']==launch['launcher_sha256']
    assert sha(SRC/'RESUME_02_PROTOCOL.txt')==freeze['protocol_sha256']
    assert sha(SRC/'RESUME_02_FREEZE.json')==summary['freeze_sha256']
    for rel,digest in freeze['original_artifact_sha256'].items():
        guard();assert sha(SRC/rel)==digest,'Original cache changed'
    for rel,digest in freeze['inputs_sha256'].items():
        guard();assert sha(ROOT/rel)==digest,'Input changed'
    logpaths=[SRC/'data'/n for n in ('source_alias_audit.jsonl','source_alias_audit_resume01.jsonl','source_alias_audit_resume02.jsonl')]
    assert sha(logpaths[-1])==summary['source_audit_sha256']
    targetpath=SRC/'data/target_membership_supplement_canonical_resume02.parquet'
    assert sha(targetpath)==summary['target_output_sha256']
    af={'before_cache_values':True,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
        'summary_sha256':sha(path),'launch_receipt_sha256':sha(launchpath),'audit_cpu_limit_seconds':CAP,
        'cache_sha256':[sha(p) for p in logpaths],'recanonicalization':False}
    save(HERE/'B6_AUDIT_FREEZE.json',af)
    targets=pq.read_table(SRC/'data/target_membership_supplement_canonical.parquet',
                         columns=['raw_key14','local_metric_key14'],use_threads=False).to_pylist()
    assert len(targets)==20
    for col in ('raw_key14','local_metric_key14'):
        assert len({r[col] for r in targets})==20 and all(TOKEN.fullmatch(r[col]) for r in targets)
    tokens={v for r in targets for v in r.values()}
    totals={'delta':36303,'growth':11177};starts={'delta':33431,'growth':0}
    combined={s:C.Counter({k:0 for k in FIELDS}) for s in totals}
    incremental={s:C.Counter({k:0 for k in FIELDS}) for s in totals}
    aliases={s:{k:set() for k in ('published','derived_raw','direct_metric')} for s in totals}
    sizes=[];last_source=0
    for stage,logpath in enumerate(logpaths):
        count=0
        with logpath.open(encoding='utf-8') as f:
            for line in f:
                if count%256==0:guard()
                assert line.endswith('\n'),'Partial JSONL row'
                r=json.loads(line);s=r['source'];assert s in totals
                rank=0 if s=='delta' else 1
                assert rank>=last_source;last_source=rank
                assert r['source_row']==combined[s]['examined_rows']<totals[s]
                assert r['state'] in STATES and re.fullmatch('[0-9a-f]{64}',r['text_sha256'])
                for kind in aliases[s]:
                    v=r[kind];assert v is None or isinstance(v,str) and TOKEN.fullmatch(v)
                    if v:aliases[s][kind].add(v)
                pub,raw,metric=r['published'],r['derived_raw'],r['direct_metric']
                hit=bool(tokens&{v for v in (pub,raw,metric) if v})
                assert r['conservative_target_hit']==hit
                counts={'examined_rows':1,r['state']:1,'metric_unknown_rows':metric is None,
                    'published_unknown_rows':pub is None,'derived_raw_unknown_rows':raw is None,
                    'published_vs_raw_discrepancy_rows':bool(pub and raw and pub!=raw),
                    'published_vs_metric_discrepancy_rows':bool(pub and metric and pub!=metric),
                    'conservative_target_matching_rows':hit}
                combined[s].update(counts)
                if stage==2:incremental[s].update(counts)
                count+=1
        sizes.append(count)
        if stage==0:assert count==31567
        if stage==1:assert count==1864 and combined['delta']['examined_rows']==33431 and combined['growth']['examined_rows']==0
    assert sizes[2]==summary['new_examined_rows']
    for s,n in totals.items():
        examined=combined[s]['examined_rows']
        assert sum(combined[s][k] for k in STATES)==examined
        combined[s].update(source_rows=n,unexamined_unknown_rows=n-examined,
                           direct_metric_distinct=len(aliases[s]['direct_metric']))
        incremental[s].update(source_rows_pending=n-starts[s],unexamined_unknown_rows=n-examined)
    assert {s:dict(c) for s,c in combined.items()}==summary['source_counts']
    assert {s:dict(c) for s,c in incremental.items()}==summary['incremental_source_counts']
    examined=sum(sizes);assert examined==summary['examined_rows'] and 47480-examined==summary['unexamined_unknown_rows']
    assert summary['cached_rows_reused']==33431 and summary['cached_rows_recanonicalized']==0
    assert summary['status']==('COMPLETE_SUPPLEMENT_CENSUS_G0_NOT_PASSED' if examined==47480
                               else 'INCOMPLETE_SUFFIX_UNKNOWN_G0_NOT_PASSED')
    expected={}
    for target in targets:
        r=dict(target);toks=set(r.values())
        for s in totals:
            for tn,tc in (('raw','raw_key14'),('metric','local_metric_key14')):
                for kind,values in aliases[s].items():r[f'{s}_{tn}_vs_{kind}']=r[tc] in values
            r[f'{s}_canonical_match']=r['local_metric_key14'] in aliases[s]['direct_metric']
            r[f'{s}_conservative_alias_match']=any(toks&values for values in aliases[s].values())
        r['canonical_match']=any(r[f'{s}_canonical_match'] for s in totals)
        r['conservative_alias_match']=any(r[f'{s}_conservative_alias_match'] for s in totals)
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=sum(c['metric_unknown_rows']+c['unexamined_unknown_rows'] for c in combined.values())
        r['T_Bstar_status']='UNKNOWN';expected[r['raw_key14']]=r
    actual=pq.read_table(targetpath,use_threads=False).to_pylist()
    assert len(actual)==20 and len({r['raw_key14'] for r in actual})==20
    assert {r['raw_key14']:r for r in actual}==expected
    for k,n in summary['target_counts'].items():assert n==sum(r[k] for r in expected.values())
    progress=load(SRC/'data/RESUME_02_PROGRESS.json')
    assert progress['prefix_sha256']==summary['source_audit_sha256']
    assert progress['new_examined_rows']==sizes[2] and progress['total_persisted_rows']==examined
    assert progress['next_rows']=={s:c['examined_rows'] for s,c in combined.items()}
    assert summary['G0_passed'] is False and summary['C_T_L_global_absence_certified'] is False
    assert summary['T_Bstar_unknown_identities']==20 and summary['new_download_bytes']==0
    memory=guard();assert sha(__file__)==af['code_sha256'] and sha(path)==af['summary_sha256']
    result={'status':'PASS_INDEPENDENT_B6_ARTIFACT_AUDIT','required_rows':47480,'cache_file_rows':sizes,
        'examined_rows':examined,'unexamined_unknown_rows':47480-examined,'duplicate_or_missing_prefix_rows':0,
        'target_counts_reconstructed':summary['target_counts'],'original_caches_unchanged':True,
        'recanonicalization_calls':0,'source_texts_decoded':0,'source_bytes_hashed_for_integrity':True,
        'worker_nonce_verified':True,'G0_passed':False,
        'T_Bstar_status':'UNKNOWN','freeze_sha256':sha(HERE/'B6_AUDIT_FREEZE.json'),
        'resources':{'prior_resume02_cpu_seconds':prior,'audit_cpu_seconds':time.process_time()-CPU0,
            'resume02_cpu_with_audit_seconds':prior+time.process_time()-CPU0,
            'original_resume_budget_conservative_used_seconds':589+5+prior+time.process_time()-CPU0,
            'historical_measured_cpu_seconds':591.375,'audit_cpu_cap_seconds':CAP,
            'wall_seconds':time.monotonic()-WALL0,**memory,**CONTROLS,'gpu_hours':0,'cloud_usd':0}}
    assert result['resources']['resume02_cpu_with_audit_seconds']<3000
    assert result['resources']['original_resume_budget_conservative_used_seconds']<3600
    save(HERE/'B6_AUDIT.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(error).__name__,
                         'detail':'No identities printed; preserved artifacts require review.'}),flush=True)
        raise SystemExit(1)

"""Private Linux CPU census; complete prescribed rows, exact frozen metric."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[k]='1'
import argparse,collections as C,hashlib,json,math,re,resource,signal,sys,time
from pathlib import Path
P=argparse.ArgumentParser();P.add_argument('input_dir');P.add_argument('output_dir');P.add_argument('--additional-prior-cpu-seconds',type=float,default=0.)
ARGS=P.parse_args();INPUT=Path(ARGS.input_dir);OUT=Path(ARGS.output_dir);OUT.mkdir(parents=True,exist_ok=True)
WALL0=time.monotonic();STOP=False
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def cpu():
    r=resource.getrusage(resource.RUSAGE_SELF);return r.ru_utime+r.ru_stime
MAN=load(INPUT/'MANIFEST.json');ACCOUNT=MAN['resource_accounting']
assert math.isfinite(ARGS.additional_prior_cpu_seconds) and ARGS.additional_prior_cpu_seconds>=0
BOOTSTRAP=float(os.environ.get('BOOTSTRAP_CPU_SECONDS','0'))
assert math.isfinite(BOOTSTRAP) and BOOTSTRAP>=0 and not (BOOTSTRAP and ARGS.additional_prior_cpu_seconds)
PRIOR=float(ACCOUNT['prior_new_phase_cpu_seconds'])+max(BOOTSTRAP,ARGS.additional_prior_cpu_seconds)
assert ACCOUNT['new_phase_cpu_limit_seconds']==7200 and 0<=PRIOR<7100
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(int(1.8*1024**3),int(1.8*1024**3)))
hard=int(math.floor(7200-PRIOR-5));soft=hard-5
resource.setrlimit(resource.RLIMIT_CPU,(soft,hard))
def stop_signal(signum,frame):
    global STOP
    STOP=True
signal.signal(signal.SIGXCPU,stop_signal);signal.signal(signal.SIGTERM,stop_signal)
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
import metric_key as metricmod
from rdkit import Chem,__version__
import formula_parser as formulamod
TOKEN=re.compile(r'[A-Z]{14}\Z')
def valid(key):return isinstance(key,str) and TOKEN.fullmatch(key) is not None
def chemistry(b):
    raw=None;metric=None;actual=None;parse_ok=False;state='OK'
    try:
        text=b.decode('ascii')
        if not text:state='EMPTY_UNKNOWN'
        else:
            raw=metricmod.plain_key(text);metric=metricmod.metric_key(text)
            if not valid(raw):raw=None
            if not valid(metric):metric=None;state='METRIC_UNKNOWN'
            mol=Chem.MolFromSmiles(text)
            if mol is not None:
                parse_ok=True
                atoms=C.Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum()!=1)
                if 0 not in atoms:actual=tuple(sorted(atoms.items()))
    except UnicodeDecodeError:state='DECODE_UNKNOWN'
    except Exception:state='EXCEPTION_UNKNOWN'
    return raw,metric,state,actual,parse_ok

def main():
    assert sha(INPUT/'MANIFEST.json')=='657ee23708de3e0d07d06b9f69da90ad8419e6f7ce769b992a19e14902795ce4'
    assert __version__=='2026.03.3'
    assert sha(metricmod.__file__)=='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
    assert sha(formulamod.__file__)=='a9009744e6a34230927c023d56c7287efeec1374cc83a9e48e4de6fd09d103d3'
    assert MAN['required_rows']==257924
    for name,spec in MAN['files'].items():
        path=INPUT/name;assert path.resolve().is_relative_to(INPUT.resolve())
        assert path.stat().st_size==spec['bytes'] and sha(path)==spec['sha256']
    fixtures=load(INPUT/'PARITY_FIXTURES.json')
    assert fixtures['rdkit']==__version__ and len(fixtures['fixtures'])==5
    for fixture in fixtures['fixtures']:
        assert metricmod.plain_key(fixture['smiles'])==fixture['plain_key']
        assert metricmod.metric_key(fixture['smiles'])==fixture['metric_key']
    freeze={'before_values':True,'manifest_sha256':sha(INPUT/'MANIFEST.json'),'code_sha256':sha(__file__),
            'metric_helper_sha256':sha(metricmod.__file__),'formula_parser_sha256':sha(formulamod.__file__),
            'rdkit':__version__,'new_phase_prior_cpu_seconds':PRIOR,'new_phase_limit_seconds':7200,
            'rlimit_cpu_soft_hard':[soft,hard],'rlimit_as_bytes':int(1.8*1024**3),
            'affinity':list(os.sched_getaffinity(0)),'source_chemistry_or_targets_read_before_freeze':False,
            'synthetic_platform_parity_fixtures_passed':5,'synthetic_fixtures_sha256':sha(INPUT/'PARITY_FIXTURES.json')}
    assert not (OUT/'RUN_FREEZE.json').exists();save(OUT/'RUN_FREEZE.json',freeze)
    rows=np.load(INPUT/'selected_rows.npy',mmap_mode='r',allow_pickle=False)
    dictionary=np.load(INPUT/'dictionary_subset.npy',mmap_mode='r',allow_pickle=False)
    targets=pq.read_table(INPUT/'targets.parquet',use_threads=False).to_pylist()
    assert rows.shape==(257924,) and not rows.dtype.hasobject
    assert dictionary.shape==(299,) and not dictionary.dtype.hasobject
    assert len(targets)==20
    for field in ('raw_key14','local_metric_key14'):
        assert len({r[field] for r in targets})==20 and all(valid(r[field]) for r in targets)
    assert (rows['source_row'][1:]>rows['source_row'][:-1]).all()
    assert int(np.count_nonzero(rows['status']!=0))==14410
    assert int(rows['local_start'][0])==0 and int(rows['local_stop'][-1])==12972198
    assert (rows['local_start'][1:]==rows['local_stop'][:-1]).all()
    assert (rows['local_stop']>rows['local_start']).all()
    assert (INPUT/'selected_texts.bin').stat().st_size==12972198
    blob=np.memmap(INPUT/'selected_texts.bin',dtype='u1',mode='r',shape=(12972198,))
    declared={};flags={}
    for r in dictionary:
        fid=int(r['formula_id']);assert fid not in declared
        b=r['record'].tobytes();assert len(b)==64
        declared[fid]=formulamod.classify(b,set())[1];flags[fid]=int(r['flag'])
    assert set(map(int,np.unique(rows['formula_id'])))==set(declared)
    tokens={r[k] for r in targets for k in ('raw_key14','local_metric_key14')}
    cache={};raw_keys=set();metric_keys=set();counts=C.Counter()
    fields=('examined_rows','unique_exact_texts_computed','exact_text_cache_hits','metric_unknown_rows',
            'raw_unknown_rows','parse_unknown_rows','actual_composition_unknown_rows','declared_composition_unknown_rows',
            'composition_comparable_rows','composition_agree_rows','composition_disagree_rows','raw_vs_metric_changed_rows',
            'target_alias_matching_rows','source_index_non_success_rows','OK','EMPTY_UNKNOWN','METRIC_UNKNOWN','DECODE_UNKNOWN','EXCEPTION_UNKNOWN')
    for k in fields:counts[k]=0
    reasons={};audit=OUT/'canonical_source_audit.jsonl'
    with audit.open('x',buffering=1) as stream:
        for i,r in enumerate(rows):
            if STOP or PRIOR+cpu()>=7180:break
            b=bytes(blob[int(r['local_start']):int(r['local_stop'])]);cache_hit=b in cache
            if cache_hit:result=cache[b];counts['exact_text_cache_hits']+=1
            else:result=chemistry(b);cache[b]=result;counts['unique_exact_texts_computed']+=1
            raw,metric,state,actual,parse_ok=result;fid=int(r['formula_id']);decl=declared[fid]
            assert flags[fid]==int(r['dictionary_flag'])
            comparable=actual is not None and decl is not None
            agree=comparable and actual==decl;disagree=comparable and actual!=decl
            if raw:raw_keys.add(raw)
            if metric:metric_keys.add(metric)
            hit=bool(tokens&{v for v in (raw,metric) if v});reason=int(r['reason']);status=int(r['status'])
            counts['examined_rows']+=1;counts[state]+=1
            increments={'metric_unknown_rows':metric is None,'raw_unknown_rows':raw is None,'parse_unknown_rows':not parse_ok,
                        'actual_composition_unknown_rows':actual is None,'declared_composition_unknown_rows':decl is None,
                        'composition_comparable_rows':comparable,'composition_agree_rows':agree,'composition_disagree_rows':disagree,
                        'raw_vs_metric_changed_rows':bool(raw and metric and raw!=metric),'target_alias_matching_rows':hit,
                        'source_index_non_success_rows':status!=0}
            for k,v in increments.items():counts[k]+=v
            rc=reasons.setdefault(str(reason),C.Counter());rc['examined_rows']+=1
            rc['metric_unknown_rows']+=metric is None;rc['composition_disagree_rows']+=disagree;rc['target_alias_matching_rows']+=hit
            stream.write(json.dumps({'selected_row_index':i,'source_row':int(r['source_row']),'formula_id':fid,
                'source_status':status,'source_reason':reason,'dictionary_flag':int(r['dictionary_flag']),
                'text_sha256':hashlib.sha256(b).hexdigest(),'text_bytes':len(b),'exact_text_cache_hit':cache_hit,
                'derived_raw':raw,'direct_metric':metric,'state':state,'parse_ok':parse_ok,'actual_signature':actual,
                'declared_signature':decl,'composition_comparable':comparable,'composition_agree':agree,
                'composition_disagree':disagree,'conservative_target_hit':hit},separators=(',',':'))+'\n')
            if (i+1)%5000==0:
                progress={'examined_rows':i+1,'required_rows':257924,'new_phase_cpu_seconds':PRIOR+cpu()}
                save(OUT/'PROGRESS.json',progress);print(json.dumps(progress),flush=True)
    examined=counts['examined_rows'];assert counts['unique_exact_texts_computed']+counts['exact_text_cache_hits']==examined
    assert counts['composition_agree_rows']+counts['composition_disagree_rows']==counts['composition_comparable_rows']
    outputs=[]
    for target in targets:
        r=dict(target);toks=set(r.values())
        for name,col in (('raw','raw_key14'),('metric','local_metric_key14')):
            r[f'{name}_vs_derived_raw']=r[col] in raw_keys;r[f'{name}_vs_direct_metric']=r[col] in metric_keys
        r['canonical_match']=r['local_metric_key14'] in metric_keys
        r['conservative_alias_match']=bool(toks&(raw_keys|metric_keys))
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=counts['metric_unknown_rows']+257924-examined;r['T_Bstar_status']='UNKNOWN';outputs.append(r)
    targetout=OUT/'target_membership_canonical.parquet';pq.write_table(pa.Table.from_pylist(outputs),targetout,compression='zstd')
    target_counts={k:sum(r[k] for r in outputs) for k in outputs[0] if isinstance(outputs[0][k],bool)}
    result={'status':'COMPLETE_SELECTED_CANONICAL_CENSUS_G0_NOT_PASSED' if examined==257924 else 'INCOMPLETE_UNKNOWN_SUFFIX_G0_NOT_PASSED',
            'selected_rows':257924,'examined_rows':examined,'unexamined_unknown_rows':257924-examined,
            'source_counts':dict(counts),'counts_by_selection_reason':{k:dict(v) for k,v in reasons.items()},
            'distinct_derived_raw_keys':len(raw_keys),'distinct_direct_metric_keys':len(metric_keys),
            'target_identities':20,'target_counts':target_counts,'G0_passed':False,'T_Bstar_unknown_identities':20,
            'C_T_L_global_absence_certified':False,'excluded_index_rows_certified':False,
            'source_audit_sha256':sha(audit),'target_output_sha256':sha(targetout),'freeze_sha256':sha(OUT/'RUN_FREEZE.json'),
            'resources':{'historical_cpu_seconds':float(ACCOUNT['historical_cpu_seconds']),
              'prior_new_phase_cpu_seconds':PRIOR,'runner_cpu_seconds':cpu(),'new_phase_cpu_seconds':PRIOR+cpu(),
              'wall_seconds':time.monotonic()-WALL0,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              'affinity':list(os.sched_getaffinity(0)),'gpu_hours':0,'cloud_rental_usd':0},
            'limits':['Operational membership of prescribed selected rows only; errors/unfinished suffix UNKNOWN.',
                      'Selected composition agreement does not certify excluded index rows; hidden training UNKNOWN.']}
    assert result['resources']['new_phase_cpu_seconds']<7200
    save(OUT/'CANONICAL_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,'detail':'Private audit/checkpoint retained; no identities printed.'}),flush=True)
        raise SystemExit(1)

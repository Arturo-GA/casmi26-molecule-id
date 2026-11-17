"""Opaque complete selected-row census; exact original-text metric and index audit."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[k]='1'
import time
CPU0,WALL0=time.process_time(),time.monotonic()
import collections as C
import hashlib,json,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=int(1.8*1024**3);CONTROLS=None
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key,plain_key
from rdkit import Chem,__version__
from formula_parser import classify
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HISTORY_CPU=58.265625;N=257924
TOKEN=re.compile(r'[A-Z]{14}\Z')
TARGET=HERE.parent/'g0_remaining_catalogues_20261116/data/target_membership_remaining_catalogues.parquet'
TARGET_SHA='b0c143cd87f863ccf6c8b83544b6f8188a21d0852d6b543181ef94680629a666'
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,x):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)
def valid(key):return isinstance(key,str) and TOKEN.fullmatch(key) is not None

def chemistry(raw_bytes):
    raw=None;metric=None;actual=None;parse_ok=False;state='OK'
    try:
        text=raw_bytes.decode('ascii')
        if not text:state='EMPTY_UNKNOWN'
        else:
            raw=plain_key(text);metric=metric_key(text)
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
    global CONTROLS
    assert len(sys.argv)==2 and re.fullmatch('[0-9a-f]{32}',sys.argv[1]),'Use bounded launcher'
    nonce=sys.argv[1];pid=os.getpid()
    save(HERE/'data/CANONICAL_WORKER_READY.json',{'pid':pid,'nonce':nonce})
    deadline=time.monotonic()+20
    while True:
        if (HERE/'data/CANONICAL_WORKER_ACK.json').exists():
            try:ack=load(HERE/'data/CANONICAL_WORKER_ACK.json')
            except (json.JSONDecodeError,OSError):ack=None
            if ack and ack.get('pid')==pid and ack.get('nonce')==nonce:break
        assert time.monotonic()<deadline,'Launcher handshake timeout before sources'
        time.sleep(.05)
    CONTROLS=limits.resource_limits()
    assert __version__=='2026.03.3' and sha(TARGET)==TARGET_SHA
    assert sha(ROOT/'tools/metric_key.py')==HELPER_SHA
    receipt_path=HERE/'data/PHASE3B_DOWNLOAD.json';receipt=load(receipt_path)
    assert receipt['status']=='COMPLETE_SELECTED_SMILES_ONLY' and not receipt['smiles_decoded']
    assert receipt['version']==13 and receipt['file_bytes']==27598766
    assert receipt['phase_charged_body_bytes']==776723379 and receipt['phase_received_body_bytes']==776706651
    assert receipt['resources']['total_phase_cpu_seconds']>=HISTORY_CPU
    package_summary=load(HERE/'PORTABLE_PACKAGE_SUMMARY.json')
    fixture_summary=load(HERE/'PORTABLE_FIXTURES.json')
    prior_new=(receipt['resources']['total_phase_cpu_seconds']-HISTORY_CPU
               +package_summary['pack_cpu_seconds']+fixture_summary['fixture_cpu_seconds'])
    assert prior_new==27.71875
    body=HERE/'data/selected_smiles.bin';assert body.stat().st_size==27598766 and sha(body)==receipt['observed_sha256']
    plan_path=HERE/'data/PHASE3B_PLAN.json';plan=load(plan_path)
    assert sha(plan_path)==receipt['plan_sha256']
    assert plan['selected_rows']==N and plan['source_data_offset']==128
    assert plan['source_file']=='casmi26-pubchem-tier/pc_smiles.npy' and plan['source_total_bytes']==5520120190
    ranges_path=HERE/'data/selected_smiles_ranges.npy'
    offsets=load(HERE/'OFFSETS_VERIFIED.json')
    assert sha(ranges_path)==offsets['selected_smiles_ranges_sha256']==plan['selected_smiles_ranges_sha256']
    dictionary=HERE/'data/dictionary.bin';dr=load(HERE/'DICTIONARY_DOWNLOAD.json')
    assert sha(dictionary)==dr['observed_sha256']=='ef366bec28e143fc7914d7a26fce501c1dc02e28b10c3d007b54a3fb97a99b58'
    flags=HERE/'data/dictionary_flags.npy';dc=load(HERE/'DICTIONARY_CENSUS.json')
    assert sha(flags)=='44bd639caeee896b0516d22150dcfe9ee287d834ffd4569045af6175a7c3a55e'
    original_names=('PROTOCOL.txt','PHASE2_PROTOCOL.txt','PHASE3A_PROTOCOL.txt','ROW_CENSUS.json',
                    'OFFSETS_VERIFIED.json','DICTIONARY_CENSUS.json','DICTIONARY_FREEZE.json',
                    'PORTABLE_PACKAGE_SUMMARY.json','PORTABLE_FIXTURES.json')
    original_pins={name:sha(HERE/name) for name in original_names}
    assert not (HERE/'CANONICAL_FREEZE.json').exists()
    frozen={'phase':'before_selected_smiles_decode','code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'CANONICAL_PROTOCOL.txt'),
            'amendment_sha256':sha(HERE/'AMENDMENT_CPU_02_PHASE3B.txt'),
            'metric_helper_sha256':HELPER_SHA,'parser_sha256':sha(HERE/'formula_parser.py'),
            'target_sha256':TARGET_SHA,'body_sha256':receipt['observed_sha256'],
            'receipt_sha256':sha(receipt_path),'plan_sha256':sha(plan_path),
            'selected_ranges_sha256':sha(ranges_path),'dictionary_sha256':sha(dictionary),
            'flags_sha256':sha(flags),'original_artifact_sha256':original_pins,
            'historical_cpu_seconds':HISTORY_CPU,'prior_new_phase_cpu_seconds':prior_new,
            'new_phase_cpu_limit_seconds':7200,'rdkit':__version__}
    frozen['launcher_sha256']=sha(HERE/'launch_canonical.ps1')
    frozen['resource_controls']=CONTROLS
    save(HERE/'CANONICAL_FREEZE.json',frozen)
    targets=pq.read_table(TARGET,columns=['raw_key14','local_metric_key14'],
                         filters=[('any_remaining_catalogue_present','=',False)]).to_pylist()
    assert len(targets)==20
    for col in ('raw_key14','local_metric_key14'):
        assert len({r[col] for r in targets})==20 and all(valid(r[col]) for r in targets)
    target_tokens={r[k] for r in targets for k in ('raw_key14','local_metric_key14')}
    rows=np.load(ranges_path,mmap_mode='r',allow_pickle=False)
    assert rows.shape==(N,) and not rows.dtype.hasobject
    assert (rows['source_row'][1:]>rows['source_row'][:-1]).all()
    assert int(np.count_nonzero(rows['status']!=0))==14410
    starts=np.array([r['start'] for r in plan['intervals']],dtype=np.int64)
    stops=np.array([r['stop'] for r in plan['intervals']],dtype=np.int64)
    destinations=np.array([r['destination_start'] for r in plan['intervals']],dtype=np.int64)
    destination_stops=np.array([r['destination_stop'] for r in plan['intervals']],dtype=np.int64)
    assert len(starts)==10011 and destinations[0]==0 and destination_stops[-1]==27598766
    assert (destination_stops-destinations==stops-starts).all()
    assert (destinations[1:]==destination_stops[:-1]).all() and (starts[1:]>=stops[:-1]).all()
    positions=np.asarray(rows['smiles_start'],dtype=np.int64)+128
    endpoints=np.asarray(rows['smiles_stop'],dtype=np.int64)+128
    which=np.searchsorted(starts,positions,side='right')-1
    assert (which>=0).all() and (positions>=starts[which]).all() and (endpoints<=stops[which]).all()
    local=destinations[which]+positions-starts[which];lengths=endpoints-positions
    assert (lengths>0).all() and int(lengths.sum())==12972198
    blob=np.memmap(body,dtype='u1',mode='r',shape=(27598766,))
    dic=np.memmap(dictionary,dtype='V64',mode='r',shape=(2844546,))
    dictionary_flags=np.load(flags,mmap_mode='r',allow_pickle=False)
    assert dictionary_flags.shape==(2844546,) and dictionary_flags.dtype==np.dtype('u1')
    declared_cache={};cache={};raw_keys=set();metric_keys=set();counts=C.Counter()
    for k in ('examined_rows','unique_exact_texts_computed','exact_text_cache_hits','metric_unknown_rows',
              'raw_unknown_rows','parse_unknown_rows','actual_composition_unknown_rows','declared_composition_unknown_rows',
              'composition_comparable_rows','composition_agree_rows','composition_disagree_rows',
              'raw_vs_metric_changed_rows','target_alias_matching_rows','source_index_non_success_rows',
              'OK','EMPTY_UNKNOWN','METRIC_UNKNOWN','DECODE_UNKNOWN','EXCEPTION_UNKNOWN'):counts[k]=0
    by_reason={};outpath=HERE/'data/canonical_source_audit.jsonl';stopped=False
    with outpath.open('x',encoding='utf-8',buffering=1) as stream:
        for i,row in enumerate(rows):
            memory=limits.memory();assert memory['peak_working_set_bytes']<int(1.8*1024**3)
            if prior_new+time.process_time()-CPU0>=7180:stopped=True;break
            start=int(local[i]);length=int(lengths[i]);b=bytes(blob[start:start+length])
            assert len(b)==length
            cache_hit=b in cache
            if cache_hit:values=cache[b];counts['exact_text_cache_hits']+=1
            else:
                values=chemistry(b);cache[b]=values;counts['unique_exact_texts_computed']+=1
            raw,metric,state,actual,parse_ok=values
            fid=int(row['formula_id']);reason=int(row['reason']);status=int(row['status'])
            declared=None
            if 0<=fid<len(dic):
                assert int(dictionary_flags[fid])==int(row['dictionary_flag'])
                if fid not in declared_cache:declared_cache[fid]=classify(dic[fid].tobytes(),set())[1]
                declared=declared_cache[fid]
            comparable=actual is not None and declared is not None
            agree=comparable and actual==declared;disagree=comparable and actual!=declared
            if raw:raw_keys.add(raw)
            if metric:metric_keys.add(metric)
            hit=bool(target_tokens&{v for v in (raw,metric) if v})
            counts['examined_rows']+=1;counts[state]+=1
            counts['metric_unknown_rows']+=metric is None;counts['raw_unknown_rows']+=raw is None
            counts['parse_unknown_rows']+=not parse_ok
            counts['actual_composition_unknown_rows']+=actual is None
            counts['declared_composition_unknown_rows']+=declared is None
            counts['composition_comparable_rows']+=comparable
            counts['composition_agree_rows']+=agree;counts['composition_disagree_rows']+=disagree
            counts['raw_vs_metric_changed_rows']+=bool(raw and metric and raw!=metric)
            counts['target_alias_matching_rows']+=hit;counts['source_index_non_success_rows']+=status!=0
            rc=by_reason.setdefault(str(reason),C.Counter())
            rc['examined_rows']+=1;rc['metric_unknown_rows']+=metric is None
            rc['composition_disagree_rows']+=disagree;rc['target_alias_matching_rows']+=hit
            record={'selected_row_index':i,'source_row':int(row['source_row']),'formula_id':fid,
                    'source_status':status,'source_reason':reason,'dictionary_flag':int(row['dictionary_flag']),
                    'text_sha256':hashlib.sha256(b).hexdigest(),'text_bytes':length,'exact_text_cache_hit':cache_hit,
                    'derived_raw':raw,'direct_metric':metric,'state':state,'parse_ok':parse_ok,
                    'actual_signature':actual,'declared_signature':declared,'composition_comparable':comparable,
                    'composition_agree':agree,'composition_disagree':disagree,'conservative_target_hit':hit}
            stream.write(json.dumps(record,separators=(',',':'))+'\n')
            if (i+1)%5000==0:
                progress={'examined_rows':i+1,'required_rows':N,'new_phase_cpu_seconds':prior_new+time.process_time()-CPU0}
                save(HERE/'data/CANONICAL_PROGRESS.json',progress);print(json.dumps(progress),flush=True)
    examined=counts['examined_rows'];assert counts['unique_exact_texts_computed']+counts['exact_text_cache_hits']==examined
    assert counts['composition_agree_rows']+counts['composition_disagree_rows']==counts['composition_comparable_rows']
    outputs=[]
    for target in targets:
        r=dict(target);tokens=set(r.values())
        for tname,tcol in (('raw','raw_key14'),('metric','local_metric_key14')):
            r[f'{tname}_vs_derived_raw']=r[tcol] in raw_keys;r[f'{tname}_vs_direct_metric']=r[tcol] in metric_keys
        r['canonical_match']=r['local_metric_key14'] in metric_keys
        r['conservative_alias_match']=bool(tokens&(raw_keys|metric_keys))
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=counts['metric_unknown_rows']+N-examined
        r['T_Bstar_status']='UNKNOWN';outputs.append(r)
    targetout=HERE/'data/target_membership_canonical.parquet'
    pq.write_table(pa.Table.from_pylist(outputs),targetout,compression='zstd')
    target_counts={k:sum(r[k] for r in outputs) for k in outputs[0] if isinstance(outputs[0][k],bool)}
    for name,digest in original_pins.items():assert sha(HERE/name)==digest
    assert sha(__file__)==frozen['code_sha256'] and sha(HERE/'CANONICAL_PROTOCOL.txt')==frozen['protocol_sha256']
    cpu=time.process_time()-CPU0;new_cpu=prior_new+cpu;assert new_cpu<7200
    result={'status':'COMPLETE_SELECTED_CANONICAL_CENSUS_G0_NOT_PASSED' if not stopped else 'CPU_CENSORED_SELECTED_CANONICAL_CENSUS_G0_NOT_PASSED',
            'selected_rows':N,'examined_rows':examined,'unexamined_unknown_rows':N-examined,
            'source_counts':dict(counts),'counts_by_selection_reason':{k:dict(v) for k,v in by_reason.items()},
            'distinct_derived_raw_keys':len(raw_keys),'distinct_direct_metric_keys':len(metric_keys),
            'target_identities':20,'target_counts':target_counts,'G0_passed':False,
            'C_T_L_global_absence_certified':False,'T_Bstar_unknown_identities':20,'excluded_index_rows_certified':False,
            'phase_received_body_bytes':receipt['phase_received_body_bytes'],'phase_charged_body_bytes':receipt['phase_charged_body_bytes'],
            'source_audit_sha256':sha(outpath),'target_output_sha256':sha(targetout),'freeze_sha256':sha(HERE/'CANONICAL_FREEZE.json'),
            'resources':{'historical_cpu_seconds':HISTORY_CPU,'prior_new_phase_cpu_seconds':prior_new,
                         'curator_cpu_seconds':cpu,'new_phase_cpu_seconds':new_cpu,'total_historical_plus_new_cpu_seconds':HISTORY_CPU+new_cpu,
                         'wall_seconds':time.monotonic()-WALL0,**limits.memory(),**CONTROLS,'gpu_hours':0,'cloud_usd':0},
            'limits':['All prescribed rows remain counted; errors and censored rows remain UNKNOWN.',
                      'Composition agreement on selected rows does not establish alignment of excluded rows.',
                      'Only operational membership in examined public catalogue; hidden training remains UNKNOWN.']}
    save(HERE/'CANONICAL_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,
                         'detail':'Private audit lines retained; no identity printed.'}),flush=True)
        raise SystemExit(1)

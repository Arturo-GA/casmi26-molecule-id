"""Bounded local SMILES curation; no network, spectra, model or score."""
import os
for env_name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[env_name]='1'
import collections as C
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
B3=HERE.parent/'g0_remaining_catalogues_20261116'
B5=HERE.parent/'g0_formula_census_20261116'
sys.path.insert(0,str(B3))
from safe_metadata import read_restricted
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as common
sys.path.insert(0,str(HERE.parent/'pubchem_membership_20261116'))
import check_membership as limits
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem,__version__
pa.set_cpu_count(1);pa.set_io_thread_count(1)
CPU0=time.process_time();WALL0=time.monotonic()
SPECS=[
 ('coconut','assets','coconut-casmi26-candidates/coco_meta.pkl',436389),
 ('pubchemlite','assets','casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl',385760),
 ('bio','assets','casmi-chebi-lmsd-structures/bio_structures.parquet',98433),
 ('pool','assets','casmi26-v2-pool/pool_meta.parquet',710701),
 ('train_visible','assets','casmi26-v2-pool/train_structs.parquet',275810),
 ('natural_products','np','natural_products.parquet',153964),
 ('external_coverage','np','external_reference_spectra/external_structure_coverage.parquet',782),
 ('external_additions','np','external_reference_spectra/external_candidate_additions.parquet',84)]
N=sum(s[3] for s in SPECS)
assert N==2061923

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def guard():
    m=common.Mem();m.cb=ctypes.sizeof(m)
    assert common.meminfo(common.handle,ctypes.byref(m),m.cb)
    assert m.peak_ws<1_800_000_000,'Memory ceiling'
    assert time.process_time()-CPU0<1790,'CPU ceiling'
    return m.peak_ws

def signature(mol):
    counts=C.Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum()!=1)
    return None if 0 in counts else tuple(sorted(counts.items()))

def texts(path,expected):
    if path.suffix=='.pkl':
        obj,_=read_restricted(path)
        assert len(obj['smiles'])==len(obj['keys'])==expected
        yield from obj['smiles']
    else:
        file=pq.ParquetFile(path);assert file.metadata.num_rows==expected
        for batch in file.iter_batches(batch_size=8192,columns=['smiles'],use_threads=False):
            yield from batch.column(0).to_pylist()

def main():
    assert __version__=='2026.03.3'
    assert len(sys.argv)==2 and re.fullmatch('[0-9a-f]{32}',sys.argv[1]),'Use bounded launcher'
    nonce=sys.argv[1];pid=os.getpid()
    save(HERE/'data/WORKER_READY.json',{'pid':pid,'nonce':nonce})
    deadline=time.monotonic()+15
    while True:
        if (HERE/'data/WORKER_ACK.json').exists():
            try:ack=load(HERE/'data/WORKER_ACK.json')
            except (json.JSONDecodeError,OSError):ack=None
            if ack and ack.get('pid')==pid and ack.get('nonce')==nonce:break
        assert time.monotonic()<deadline,'Launcher handshake timeout before source access'
        time.sleep(0.05)
    limits.MEMORY_LIMIT=1_600_000_000
    enforced=limits.resource_limits()
    data=HERE/'data';data.mkdir(exist_ok=True)
    assert not (HERE/'FREEZE.json').exists(),'Preserve prior run'
    provenance=load(B3/'PROVENANCE_VALIDATION.json')
    assert provenance['status']=='actual_mount_provenance_verified'
    pins={(x['label'],x['file_name']):x for x in provenance['files']}
    source_pins=[]
    for name,label,file,count in SPECS:
        path=B3/'data'/label/file;pin=pins[(label,file)]
        assert sha(path)==pin['file_sha256']
        source_pins.append(dict(name=name,path=str(path.relative_to(ROOT)),rows=count,
                                sha256=pin['file_sha256'],mount_hash_type=pin['mount_hash_type']))
    bio='casmi-chebi-lmsd-structures/bio_meta.pkl'
    assert sha(B3/'data/assets'/bio)==pins[('assets',bio)]['file_sha256']
    assert load(B3/'summary.json')['parity']['bio_pickle_parquet_key_smiles_exact_row_order']
    dic=load(B5/'DICTIONARY_CENSUS.json');alias=B5/'data/target_signature_aliases.parquet'
    assert sha(alias)==dic['private_aliases_sha256']
    freeze={'before_source_values':True,'sources':source_pins,'rows_expected':N,
        'targets':20,'alias_sha256':sha(alias),'dictionary_census_sha256':sha(B5/'DICTIONARY_CENSUS.json'),
        'provenance_sha256':sha(B3/'PROVENANCE_VALIDATION.json'),'b3_summary_sha256':sha(B3/'summary.json'),
        'schemas_sha256':sha(B3/'schemas.json'),
        'bio_duplicate_sha256':pins[('assets',bio)]['file_sha256'],
        'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
        'metric_helper_sha256':sha(ROOT/'tools/metric_key.py'),'restricted_loader_sha256':sha(B3/'safe_metadata.py'),
        'rdkit':__version__,'cpu_limit_seconds':1800,'resource_enforcement':enforced,
        'launcher_sha256':sha(HERE/'launch.ps1'),'gpu_hours':0,'cloud_usd':0}
    assert freeze['metric_helper_sha256']=='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
    save(HERE/'FREEZE.json',freeze)
    target_rows=pq.read_table(alias,use_threads=False).to_pylist()
    targets={};signatures=set()
    for row in target_rows:
        raw=row['raw_key14'];key=row['local_metric_key14']
        assert re.fullmatch('[A-Z]{14}',key)
        sig=tuple(tuple(v) for v in json.loads(row['signature']))
        if raw in targets:assert targets[raw]==(key,sig)
        targets[raw]=(key,sig);signatures.add(sig)
    assert len(targets)==20 and len(signatures)==19
    by_metric=C.defaultdict(set)
    for raw,(key,_) in targets.items():by_metric[key].add(raw)
    results=[];all_hits=set();total_rows=0;current_source=None;counts=None;source_hits=set()
    candidates_path=data/'possible_rows.jsonl';matches_path=data/'matched_rows.jsonl'
    assert not candidates_path.exists() and not matches_path.exists()
    status='COMPLETE';stop_type=None
    try:
        with candidates_path.open('x',encoding='utf-8') as possible,matches_path.open('x',encoding='utf-8') as matches:
            for name,label,file,expected in SPECS:
                current_source=name;counts=C.Counter();source_hits=set();path=B3/'data'/label/file
                for row,value in enumerate(texts(path,expected)):
                    assert time.process_time()-CPU0<1770,'CPU safety margin'
                    category=None;key=None;sig=None;smiles=None
                    if isinstance(value,bytes):
                        try:smiles=value.decode('utf-8')
                        except UnicodeDecodeError:category='decode_failure'
                    elif isinstance(value,str):smiles=value
                    else:category='invalid_type'
                    if category is None and not smiles:category='empty_text'
                    if category is None:
                        try:mol=Chem.MolFromSmiles(smiles)
                        except Exception:mol=None
                        if mol is None:category='parse_failure'
                        else:
                            sig=signature(mol)
                            if sig is None:counts['unspecified_atom_fallback']+=1
                            if sig is not None and sig not in signatures:category='different_heavy_composition'
                            else:
                                counts['metric_attempts']+=1
                                try:key=metric_key(smiles)
                                except Exception:key=None
                                if not isinstance(key,str) or not re.fullmatch('[A-Z]{14}',key):category='metric_unscorable'
                                elif key in by_metric:category='exact_match'
                                else:category='valid_key_nonmatch'
                            del mol
                    counts['rows']+=1;counts[category]+=1;total_rows+=1
                    if category!='different_heavy_composition':
                        record={'source':name,'row':row,'category':category,'metric_key':key,
                                'smiles_sha256':hashlib.sha256(smiles.encode('utf-8')).hexdigest() if smiles is not None else None}
                        possible.write(json.dumps(record,separators=(',',':'))+'\n')
                        if category=='exact_match':
                            raw_hits=by_metric[key];source_hits.update(raw_hits);all_hits.update(raw_hits)
                            for raw in sorted(raw_hits):matches.write(json.dumps({**record,'target_raw_key14':raw},separators=(',',':'))+'\n')
                    if total_rows%2048==0:guard()
                    if total_rows%50000==0:
                        save(HERE/'PROGRESS.json',{'status':'RUNNING','source':name,'rows_examined':total_rows,'cpu_seconds':time.process_time()-CPU0})
                        assert possible.tell()+matches.tell()<300_000_000,'Artifact ceiling'
                assert counts['rows']==expected
                results.append({'source':name,'complete':True,'expected_rows':expected,'counts':dict(counts),'target_identities_present':len(source_hits)})
                gc.collect();guard()
                print(json.dumps({'source':name,'complete':True,'rows':expected,'cpu_seconds':time.process_time()-CPU0}),flush=True)
    except Exception as exc:
        status='INCOMPLETE';stop_type=type(exc).__name__
        save(data/'stop_error.json',{'type':stop_type,'message':str(exc)})
        if current_source is not None and (not results or results[-1]['source']!=current_source):
            results.append({'source':current_source,'complete':False,'counts':dict(counts or {}),'target_identities_present':len(source_hits)})
    if status=='COMPLETE':assert total_rows==N and len(results)==8
    output=[{'raw_key14':raw,'present_in_examined_local_smiles':raw in all_hits,
             'absence_certified':False,'T_Bstar_status':'UNKNOWN'} for raw in targets]
    pq.write_table(pa.Table.from_pylist(output),data/'target_membership.parquet',compression='zstd')
    mem=common.Mem();mem.cb=ctypes.sizeof(mem)
    assert common.meminfo(common.handle,ctypes.byref(mem),mem.cb)
    summary={'status':status,'stop_error_type':stop_type,'rows_expected':N,'rows_examined':total_rows,
        'sources':results,'target_identities':20,'target_identities_present':len(all_hits),
        'targets_without_observed_match':20-len(all_hits),'G0_passed':False,'T_Bstar_status':'UNKNOWN',
        'target_output_sha256':sha(data/'target_membership.parquet'),'possible_rows_sha256':sha(candidates_path),
        'matched_rows_sha256':sha(matches_path),'freeze_sha256':sha(HERE/'FREEZE.json'),
        'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
        'peak_working_set_bytes':mem.peak_ws,'cpu_cores':1,
        'gpu_hours':0,'cloud_usd':0,'new_download_bytes':0,'model_training':False,'scores_computed':False,
        'limits':'Index-free composition from original SMILES; unresolved chemistry is not certified absence. No global C/T/L claim.'}
    save(HERE/'SUMMARY.json',summary);save(HERE/'PROGRESS.json',{'status':status,'rows_examined':total_rows})
    print(json.dumps({k:summary[k] for k in ('status','rows_expected','rows_examined','target_identities_present','cpu_seconds')}),flush=True)

if __name__=='__main__':main()

"""R69 real query-window preflight, CPU only; checkpoint/resume is content-bound.

Only public catalogue candidates and query precursor/adduct/opaque IDs are read.
No scores, models, answers or prediction outputs are read or produced.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import ast
import base64
from collections import Counter
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA='d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
V17_SHA='b87bdef31f916bdfb498b3b2345c42b213989a9a5a566cb51a510ece7fa7cd0c'
CHEM_SHA='99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1'
UNKEYABLE='Unidentifiable recovered structure; refusing silent acceptance'
PAYLOAD_SHA='05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'
POLICY_SHA='40bb88d743a28bc220ddb6a0e7e70a300c69fd16b9affb8afa26c5d675d4610a'
PARENT_DIAGNOSTIC_SHA='eb55be6cc2b17b9a278dd89dc6c5d1ce5a838051135eb2cc79adf43c2855ef77'
EXPECTED_QUERIES=40
EXPECTED_SPECTRA=137
REPORT_NAME='r69_pubchem_preflight.json'
PROTOCOL='R69_REAL_CATALOGUE_PREFLIGHT_V1'
INPUT_NAMES=('queries.parquet','sample.csv','reference_mask.json','reference_identity_lookup.parquet',
             'metric_key.py','component_mask.py','safe_manifest.json','public_0480.ipynb')
sys.dont_write_bytecode=True
class ControlledBudgetExhausted(Exception):
    """Normal diagnostic stop, distinct from unexpected exceptions."""

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module
def one(paths,label):
    paths=list(paths);assert len(paths)==1,(label,len(paths));return paths[0]
def literal(code,name):
    items=[ast.literal_eval(n.value) for n in ast.parse(code).body if isinstance(n,ast.Assign)
      and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name]
    return one(items,name)

def install_metric_cache(metric):
    """Wrap the original identity function; cache None, never cache exceptions."""
    assert not hasattr(metric.metric_key,'cache_info'),'Identity function already wrapped'
    original=metric.metric_key
    metric.metric_key=lru_cache(maxsize=200000)(original)
    return original

def inspect_candidate(smiles,mask,chem,metric):
    """No broad error suppression: unexpected mask exceptions remain blocking."""
    Chem=chem._rdkit()['Chem']
    raw_parsed=Chem.MolFromSmiles(smiles) if smiles else None
    adapter_string=str(smiles)
    exact_string=type(smiles) is str
    parsed=raw_parsed if exact_string else (Chem.MolFromSmiles(adapter_string) if adapter_string else None)
    decoded=bytes(smiles).decode('utf-8') if isinstance(smiles,(bytes,np.bytes_)) else None
    decoded_parsed=Chem.MolFromSmiles(decoded) if decoded else None
    public_key=chem.score_key(smiles)
    public_adapter_key=public_key if exact_string else chem.score_key(adapter_string)
    public_decoded_key=chem.score_key(decoded) if decoded is not None else None
    actual_key=metric.metric_key(adapter_string)
    mask_error=None
    try:withdrawn=bool(mask.forbidden(adapter_string))
    except AssertionError as exc:
        if str(exc)!=UNKEYABLE:raise
        mask_error=str(exc);withdrawn=None
    if mask_error:assert actual_key is None,'Mask says unkeyable but metric key exists'
    reason=None
    if parsed is None:reason='smiles_parse_or_sanitize_failure'
    elif parsed.GetNumAtoms()==0:reason='empty_molecule'
    elif actual_key is None:
        Chem.RemoveStereochemistry(parsed)
        try:canonical=metric._canon().Canonicalize(parsed)
        except Exception as exc:reason='tautomer_failure:'+type(exc).__name__
        else:
            try:inchi=Chem.MolToInchiKey(canonical)
            except Exception as exc:reason='inchi_failure:'+type(exc).__name__
            else:
                assert not inchi,'Non-reproducible invalid metric identity'
                reason='inchi_key_unavailable'
    mismatch=public_key!=actual_key
    coercion_failure=bool(raw_parsed is not None and parsed is None or public_key is not None and actual_key is None and decoded is not None)
    anomaly=bool(reason or mask_error or mismatch or coercion_failure)
    return dict(public_parser_would_reject=raw_parsed is None,
      public_score_key_would_reject=public_key is None,
      metric_key_none=actual_key is None,mask_unkeyable_assertion=bool(mask_error),
      mask_withdrawn=withdrawn,public_metric_key_disagreement=mismatch,
      anomaly=anomaly,reason=reason,public_score_key=public_key,metric_key=actual_key,
      raw_input_type=type(smiles).__name__,raw_input_repr=repr(smiles),
      adapter_str_parser_reject=parsed is None,decoded_parser_reject=decoded_parsed is None if decoded is not None else None,
      decoded_smiles=decoded,public_adapter_str_score_key=public_adapter_key,
      public_decoded_score_key=public_decoded_key,possible_adapter_coercion_failure=coercion_failure)

def load_stores(input_root):
    prior=one((p.parent for p in input_root.rglob('pc_lsid.npy')),'prior directory')
    tier=one((p.parent for p in input_root.rglob('pc_mass.npy')),'tier directory')
    stores=[];headers=[]
    for name,directory,prefix in [('tier',tier,'pc'),('delta_pc',prior,'delta_pc'),('growth_pc',prior,'growth_pc')]:
        store={'name':name};paths={}
        for field,suffix in [('mass','mass'),('off','off'),('buf','smiles'),('ls','lsid'),('lp','lpmid'),
          ('sm','src_mask'),('np','np'),('lotus','lotus_refs'),('syn','lsynonyms'),('src_observed','src_observed')]:
            if name=='tier' and field=='src_observed':continue
            base=directory if field in ('mass','off','buf') or name!='tier' else prior
            p=base/(prefix+'_'+suffix+'.npy');assert p.is_file(),str(p)
            values=np.load(p,mmap_mode='r',allow_pickle=False)
            store[field]=values;paths[field]=p
        n=len(store['mass'])
        assert store['mass'].ndim==1 and store['off'].shape==(n+1,) and store['buf'].ndim==1
        assert int(store['off'][0])==0 and int(store['off'][-1])==len(store['buf'])
        for field,values in store.items():
            if field not in ('name','off','buf'):assert values.shape==(n,),(name,field)
        stores.append(store)
        headers.append(dict(name=name,rows=n,files={field:dict(path=str(p),bytes=p.stat().st_size,
          shape=list(store[field].shape),dtype=str(store[field].dtype)) for field,p in paths.items()}))
    return stores,headers

def window_signature(stores,target):
    """Read only exact window bytes; no decoding, candidate identities or scores."""
    segments=[];cursor=0;files=[]
    for store in stores:
        tol=float(target)*10.0*1e-6;a=int(np.searchsorted(store['mass'],target-tol,'left'));b=int(np.searchsorted(store['mass'],target+tol,'right'))
        assert np.all(np.diff(store['mass'][a:b])>=0)
        segments.append((cursor,cursor+b-a,store['name'],a));cursor+=b-a
        off=np.asarray(store['off'][a:b+1],np.int64)
        raw=bytes(store['buf'][int(off[0]):int(off[-1])]) if b>a else b''
        digest=hashlib.sha256(np.asarray(store['mass'][a:b]).tobytes()+off.tobytes()+raw).hexdigest()
        prior_hashes={field:hashlib.sha256(np.asarray(values[a:b]).tobytes()).hexdigest()
          for field,values in store.items() if field not in ('name','mass','off','buf')}
        files.append(dict(store=store['name'],start=a,end=b,rows=b-a,
          window_mass_offsets_smiles_sha256=digest,prior_window_sha256=prior_hashes))
    return segments,files,cursor


def policy_classification(result):
    """Only the tested parser-invalid exemption is allowed; other faults block."""
    deferred=bool(result['mask_unkeyable_assertion'] and result['raw_input_type']=='str'
      and result['public_parser_would_reject'] and result['metric_key_none']
      and result['public_score_key_would_reject'] and not result['possible_adapter_coercion_failure'])
    return dict(parser_invalid_deferred=int(deferred),
      parser_valid_unkeyable=int(result['mask_unkeyable_assertion'] and not result['public_parser_would_reject']),
      unhandled_unkeyable=int(result['mask_unkeyable_assertion'] and not deferred),
      coercion_fault=int(result['possible_adapter_coercion_failure']),
      identity_disagreement=int(result['public_metric_key_disagreement']))


def pool_window_signature(pool,target,ppm):
    mass,smiles,keys=pool;tol=float(target)*float(ppm)*1e-6
    a=int(np.searchsorted(mass,target-tol,'left'));b=int(np.searchsorted(mass,target+tol,'right'))
    h=hashlib.sha256(np.asarray(mass[a:b]).tobytes())
    for s,k in zip(smiles[a:b],keys[a:b]):
        h.update(json.dumps([str(s),str(k)],ensure_ascii=True,separators=(',',':')).encode()+b'\n')
    return dict(ppm=float(ppm),start=a,end=b,rows=b-a,window_sha256=h.hexdigest())


def validate_resume(prior_path,expected_sha,bindings,groups,stores,pool):
    """Validate completed windows without repeating any identity computation."""
    assert expected_sha and sha(prior_path)==expected_sha,'Unexpected checkpoint hash'
    prior=json.loads(Path(prior_path).read_text(encoding='utf-8'))
    assert prior['protocol']==PROTOCOL and prior['status']=='INCOMPLETE_CPU_DIAGNOSIS'
    assert prior['error'] is None and prior['controlled_budget_stop'] is True and prior['stop_reason']=='budget_exhausted', 'Only a controlled budget stop may resume automatically'
    assert prior['bindings']==bindings,'Source, policy, inputs or producer payload changed'
    assert prior['diagnostic_script_sha256']==sha(__file__),'Diagnostic code changed; no automatic resume'
    assert prior['expected_windows']==EXPECTED_QUERIES
    assert prior['answers_loaded'] is False and prior['models_loaded'] is False
    windows=prior['windows'];indices=[w['query_index'] for w in windows]
    assert len(windows)==prior['completed_windows']<EXPECTED_QUERIES
    assert indices==list(range(len(windows))),'Only sequential committed windows may resume'
    committed=Counter()
    for w in windows:committed.update(w['counts'])
    assert dict(committed)==prior['cumulative_complete_window_totals']
    current_indices=prior['current_run_completed_indices']
    assert len(current_indices)==len(set(current_indices)) and set(current_indices)<=set(indices)
    assert sum(w['counts']['rows'] for w in windows if w['query_index'] in current_indices)==prior['current_run_committed_rows']
    assert prior['current_run_rows_inspected']-prior['current_run_committed_rows']==prior['current_run_partial_rows']>=0
    verified=[]
    for qi,w in enumerate(windows):
        mid,sub=groups[qi];values=sub.nm.values[np.isfinite(sub.nm.values)];assert len(values)
        target=float(np.median(values))
        assert str(mid)==w['query_id'] and target.hex()==w['target_mass_hex'],'Query order/mass changed'
        _,signature,rows=window_signature(stores,target)
        assert signature==w['stores'] and rows==w['counts']['rows'],'Catalogue window changed'
        assert [pool_window_signature(pool,target,r['ppm']) for r in w['main_pool']['windows']]==w['main_pool']['windows']
        assert w['production_filter_checked'] is True and w['main_pool']['production_filter_checked'] is True
        verified.append(dict(query_index=qi,rows=rows,window_hashes_verified=True,identity_calls=0))
    return prior,verified


def main(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import rdkit
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    assert rdkit.__version__=='2026.03.3','Install official RDKit before diagnosis'
    assert 0<float(args.max_seconds)<=6900,'Budget must leave time for checkpoint/wrapper'
    started=time.monotonic();payload=Path(args.payload).resolve();out=Path(args.output_root).resolve()
    out.mkdir(parents=True,exist_ok=True)
    report_path=out/REPORT_NAME;records_path=out/'r69_pubchem_candidate_anomalies.jsonl'
    assert not report_path.exists() and not records_path.exists(),'Refuse to overwrite prior evidence'
    manifest_path=payload/'launch_manifest.json';assert sha(manifest_path)==PAYLOAD_SHA
    manifest=json.loads(manifest_path.read_text())
    assert manifest['experiment']=='R69_FRESH_MASS_CONFIRMATION'
    assert manifest['n_queries']==EXPECTED_QUERIES and manifest['n_spectra']==EXPECTED_SPECTRA
    assert manifest['labels_uploaded'] is False and manifest['query_truth_mapping_uploaded'] is False
    for name in INPUT_NAMES:assert sha(payload/name)==manifest['files'][name],name
    assert sha(payload/'public_0480.ipynb')==SOURCE_SHA
    policy_path=Path(args.policy).resolve();assert sha(policy_path)==POLICY_SHA,'Unexpected production mask'
    policy=load('r69_exact_pubchem_policy',policy_path)
    source_receipt=policy.preflight_pubchem_sources(payload/'public_0480.ipynb')
    metric=load('metric_key',payload/'metric_key.py');install_metric_cache(metric)
    masks=load('component_mask',payload/'component_mask.py');mask=masks.RetrievalMask(payload)
    chem_path=one((p for p in Path(args.input_root).rglob('chem.py')
      if 'casmi26-v3-models' in p.parts and p.parent.name=='casmi'),'exact public V3 chemistry helper')
    assert sha(chem_path)==CHEM_SHA;chem=load('r69_public_v3_chem',chem_path)
    nb=json.loads((payload/'public_0480.ipynb').read_bytes())
    frozen=base64.b64decode(literal(''.join(nb['cells'][11]['source']),'FROZEN_B64'),validate=True)
    assert hashlib.sha256(frozen).hexdigest()==FROZEN_SHA
    cell34=''.join(json.loads(frozen)['cells'][34]['source'])
    v17=literal(cell34,'V17_PATCH');assert hashlib.sha256(v17.encode()).hexdigest()==V17_SHA
    fn=one((n for n in ast.parse(v17).body if isinstance(n,ast.FunctionDef)
      and n.name=='_window_bundle'),'exact final window function')
    stores,headers=load_stores(Path(args.input_root))
    scope={'np':np,'PPM':10.,'_W':{'pc_stores':stores}}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'exact_public_window_bundle','exec'),scope)
    pool_path=one(Path(args.input_root).rglob('pool_meta.parquet'),'main pool metadata')
    pool=policy.load_pool_metadata(pool_path)
    pool_header=dict(path=str(pool_path),bytes=pool_path.stat().st_size,rows=len(pool[0]),sha256=sha(pool_path))
    query=pq.read_table(payload/'queries.parquet',columns=['molecule_id','adduct','precursor_mz'],use_threads=False).to_pandas()
    assert len(query)==EXPECTED_SPECTRA
    query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(np.float64),query.adduct.values)
    assert np.all(np.isfinite(query.nm.values)) and np.all(query.nm.values>0),'Unrecognized/invalid query mass'
    groups=list(query.groupby('molecule_id',sort=False));assert len(groups)==EXPECTED_QUERIES
    bindings=dict(payload_manifest_sha256=PAYLOAD_SHA,input_sha256={n:sha(payload/n) for n in INPUT_NAMES},
      source_pins=dict(notebook=SOURCE_SHA,frozen=FROZEN_SHA,v17=V17_SHA,chem=CHEM_SHA),
      production_policy_sha256=POLICY_SHA,parent_diagnostic_sha256=PARENT_DIAGNOSTIC_SHA,
      main_pool_sha256=pool_header['sha256'])
    prior=None;verified=[]
    if args.resume_report:
        prior,verified=validate_resume(args.resume_report,args.resume_sha256,bindings,groups,stores,pool)
    else:assert not args.resume_sha256,'Checkpoint hash supplied without report'
    prior_windows=[] if prior is None else prior['windows']
    windows=list(prior_windows);current_indices=[];run_inspected=0;run_committed=0
    cache={};raw_types=Counter();anomaly_count=0;budget_exhausted=False;error=None
    active_index=None;active_counts=Counter();phase='starting';complete=False

    def check_budget():
        if time.monotonic()-started>args.max_seconds:
            raise ControlledBudgetExhausted('Controlled time budget; checkpoint is not validation success')

    def checkpoint():
        committed=Counter()
        for w in windows:committed.update(w['counts'])
        faults={k:int(committed.get(k,0)) for k in
          ('parser_valid_unkeyable','unhandled_unkeyable','coercion_fault','identity_disagreement')}
        gate=bool(complete and len(windows)==EXPECTED_QUERIES and not any(faults.values()) and error is None)
        status='COMPLETE_CPU_DIAGNOSIS' if complete else 'INCOMPLETE_CPU_DIAGNOSIS'
        report=dict(protocol=PROTOCOL,status=status,validation_gate_passed=gate,expected_windows=EXPECTED_QUERIES,
          completed_windows=len(windows),remaining_indices=list(range(len(windows),EXPECTED_QUERIES)),
          windows=windows,cumulative_complete_window_totals=dict(committed),scientific_policy_faults=faults,
          current_run_completed_indices=current_indices,current_run_rows_inspected=run_inspected,
          current_run_committed_rows=run_committed,current_run_partial_rows=run_inspected-run_committed,
          active_query_index=active_index,active_partial_counts=dict(active_counts),phase=phase,
          budget_exhausted=budget_exhausted,controlled_budget_stop=budget_exhausted,
          stop_reason='all_40_windows_complete' if complete else ('budget_exhausted' if budget_exhausted else ('unexpected_exception' if error else 'checkpoint')),
          error=error,bindings=bindings,source_preflight=source_receipt,stores=headers,main_pool=pool_header,
          prior_report_sha256=sha(args.resume_report) if prior else None,
          prior_completed_windows=len(prior_windows),prior_windows_verified_without_identity_calls=verified,
          prior_partial_rows_observed=prior['current_run_partial_rows'] if prior else 0,
          prior_partial_window_rechecked=bool(prior and prior['current_run_partial_rows']),
          cross_run_unique_smiles_not_claimed=True,identity_cache_not_persisted=True,
          unique_input_smiles_inspected_this_run=len(cache),raw_input_type_counts_this_run=dict(raw_types),
          original_metric_key_memoized=True,metric_key_cache=metric.metric_key.cache_info()._asdict(),
          candidate_anomaly_records_this_run=anomaly_count,anomaly_file=records_path.name,
          anomaly_sha256=sha(records_path) if records_path.exists() else None,
          diagnostic_script_sha256=sha(__file__),rdkit=rdkit.__version__,python=sys.version,
          arrow_cpu_threads=pa.cpu_count(),arrow_io_threads=pa.io_thread_count(),
          elapsed_seconds=time.monotonic()-started,answers_loaded=False,query_truth_mapping_loaded=False,
          models_loaded=False,gpu_used=False,predictions_generated=False,submission=False,
          scientific_policy_changed=False,public_ranker_provenance_eligibility_not_established=True,
          scope='input_identity_and_prior_alignment_only; no model/logit/fingerprint ranking or output accuracy')
        temp=report_path.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        os.replace(temp,report_path)
        return report

    try:
        with records_path.open('w',encoding='utf-8') as records:
            checkpoint()
            for qi in range(len(prior_windows),EXPECTED_QUERIES):
                check_budget();active_index=qi;active_counts=Counter();phase='catalogue_window'
                mid,sub=groups[qi];target=float(np.median(sub.nm.values[np.isfinite(sub.nm.values)]))
                smiles,priors=scope['_window_bundle'](target)
                segments,window_files,n=window_signature(stores,target);assert n==len(smiles)
                assert all(np.asarray(a).shape==(n,) for a in priors.values()),'Prior row alignment'
                expected_keep=[];last_progress=time.monotonic();seg=0;first_fault_logged=False
                for i,s in enumerate(smiles):
                    check_budget();ck=(type(s).__name__,s)
                    if ck not in cache:cache[ck]=inspect_candidate(s,mask,chem,metric)
                    result=cache[ck];classification=policy_classification(result)
                    run_inspected+=1;active_counts['rows']+=1;raw_types[type(s).__name__]+=1
                    active_counts.update(classification)
                    active_counts['withdrawn_rows']+=int(result['mask_withdrawn'] is True)
                    expected_keep.append(result['mask_withdrawn'] is not True)
                    for field in ('public_parser_would_reject','public_score_key_would_reject','metric_key_none',
                      'mask_unkeyable_assertion','public_metric_key_disagreement','anomaly','possible_adapter_coercion_failure'):
                        active_counts[field]+=int(result[field])
                    if result['anomaly']:
                        while i>=segments[seg][1]:seg+=1
                        start,end,store,a=segments[seg]
                        item={k:v for k,v in result.items() if k!='mask_withdrawn'}
                        item.update(query_index=qi,store=store,store_row=a+i-start,smiles=str(s),
                          smiles_sha256=hashlib.sha256(str(s).encode()).hexdigest(),policy=classification)
                        records.write(json.dumps(item,allow_nan=False)+'\n');records.flush();anomaly_count+=1
                        if result['mask_unkeyable_assertion'] and not first_fault_logged:
                            print('R69_FIRST_UNKEYABLE',json.dumps({k:item[k] for k in
                              ('query_index','store','store_row','smiles_sha256','reason','policy')}),flush=True)
                            first_fault_logged=True
                    if time.monotonic()-last_progress>=30:
                        print('R69_CPU_PROGRESS',qi+1,'/40','row',i+1,'/',n,
                          'elapsed_seconds',round(time.monotonic()-started,1),flush=True)
                        last_progress=time.monotonic()
                check_budget();phase='actual_production_filter';policy_receipts=[]
                selected,selected_priors=policy.filter_bundle(smiles,priors,mask=mask,sink=policy_receipts.append,
                  stage='pubchem_before_pass1',defer_public_parser_rejects=True)
                expected_keep=np.asarray(expected_keep,dtype=bool)
                assert selected==[s for s,k in zip(smiles,expected_keep) if k]
                assert len(policy_receipts)==1 and policy_receipts[0]['parser_invalid_deferred']==active_counts['parser_invalid_deferred']
                assert set(selected_priors)==set(priors)
                for k,v in priors.items():
                    assert selected_priors[k].dtype==v.dtype
                    assert selected_priors[k].tobytes()==np.asarray(v)[expected_keep].tobytes(),'Prior values/order changed'
                check_budget();phase='main_pool_production_filter';pool_receipts=[]
                pids=policy.pool_reference_indices(*pool,target,mask=mask,sink=pool_receipts.append)
                assert len(pool_receipts) in (1,2) and pool_receipts[0]['ppm']==10.
                assert len(pool_receipts)==1 or pool_receipts[1]['ppm']==30.
                assert np.all(np.diff(pids)>0) and (not len(pids) or (pids.min()>=0 and pids.max()<len(pool[0])))
                pool_windows=[pool_window_signature(pool,target,r['ppm']) for r in pool_receipts]
                assert all(w['rows']==r['rows_before'] for w,r in zip(pool_windows,pool_receipts))
                window=dict(query_index=qi,query_id=str(mid),target_mass=target,target_mass_hex=target.hex(),
                  counts=dict(active_counts),stores=window_files,production_filter_checked=True,
                  production_filter_receipt=policy_receipts[0],aligned_prior_names=sorted(priors),
                  prior_shapes={k:list(v.shape) for k,v in priors.items()},
                  main_pool=dict(production_filter_checked=True,windows=pool_windows,receipts=pool_receipts,
                    retained_rows=len(pids),retained_original_pids_sha256=hashlib.sha256(pids.tobytes()).hexdigest()))
                windows.append(window);current_indices.append(qi);run_committed+=active_counts['rows']
                active_index=None;active_counts=Counter();phase='window_committed'
                checkpoint()
                print('R69_WINDOW_COMPLETE',qi+1,'/40','rows',n,'elapsed_seconds',round(time.monotonic()-started,1),flush=True)
        assert [w['query_index'] for w in windows]==list(range(EXPECTED_QUERIES))
        complete=True;phase='complete'
    except ControlledBudgetExhausted:
        budget_exhausted=True;print('R69_CONTROLLED_BUDGET_STOP checkpoint saved; not validation success',flush=True)
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=str(exc),phase=phase,query_index=active_index)
        raise
    finally:
        report=checkpoint()
        print('R69_CPU_REPORT',json.dumps({k:report[k] for k in ('status','validation_gate_passed','completed_windows',
          'scientific_policy_faults','current_run_partial_rows','elapsed_seconds')}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--payload',required=True);parser.add_argument('--policy',required=True)
    parser.add_argument('--input-root',default='/kaggle/input');parser.add_argument('--output-root',default='/kaggle/working')
    parser.add_argument('--resume-report');parser.add_argument('--resume-sha256')
    parser.add_argument('--max-seconds',type=float,default=6900.)
    main(parser.parse_args())

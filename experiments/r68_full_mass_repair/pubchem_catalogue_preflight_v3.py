"""Resume CPU diagnosis after18 committed windows; no scientific change.

python pubchem_catalogue_preflight_v3.py --payload DIR --input-root /kaggle/input
  --resume-report REPORT_JSON --output-root /kaggle/working [--max-seconds 1500]

Reads only query precursor/adduct/opaqueID, global retrieval mask and public
catalogue windows. Anomaly records are public input candidates, never answers.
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
PRIOR_REPORT_SHA='068578ac5d1dd57676cbda10dcd38a76c7daff8e631daf9c477f296286fdf82b'
PRIOR_SCRIPT_SHA='6b58a528fec31f326391104d1a3f2a2931d4dca34ab626324e3fbadc3ebe8bd2'
PENDING_ORDER=[18,19]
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
        tol=target*10e-6;a=int(np.searchsorted(store['mass'],target-tol,'left'));b=int(np.searchsorted(store['mass'],target+tol,'right'))
        assert np.all(np.diff(store['mass'][a:b])>=0)
        segments.append((cursor,cursor+b-a,store['name'],a));cursor+=b-a
        off=np.asarray(store['off'][a:b+1],np.int64)
        raw=bytes(store['buf'][int(off[0]):int(off[-1])]) if b>a else b''
        digest=hashlib.sha256(np.asarray(store['mass'][a:b]).tobytes()+off.tobytes()+raw).hexdigest()
        files.append(dict(store=store['name'],start=a,end=b,rows=b-a,window_mass_offsets_smiles_sha256=digest))
    return segments,files,cursor

def validate_resume(prior_path,payload,inputs,groups,stores,*,expected_sha=PRIOR_REPORT_SHA):
    assert sha(prior_path)==expected_sha,'Unexpected prior report; do not resume'
    prior=json.loads(Path(prior_path).read_text(encoding='utf-8'))
    assert prior['status']=='INCOMPLETE_CPU_DIAGNOSIS' and prior['completed_windows']==18
    assert prior['revision']==2
    assert prior['diagnostic_script_sha256']==PRIOR_SCRIPT_SHA
    assert prior['source_pins']==dict(notebook=SOURCE_SHA,frozen=FROZEN_SHA,v17=V17_SHA,chem=CHEM_SHA)
    assert prior['input_sha256']=={n:sha(payload/n) for n in inputs},'Input changed across continuation'
    assert prior['answers_loaded'] is False and prior['scientific_policy_changed'] is False
    assert len(prior['windows'])==18 and [w['query_index'] for w in prior['windows']]==list(range(18))
    prior_run_indices=set(prior['completed_processing_order'])
    assert len(prior_run_indices)==prior['resumed_completed_windows']==10
    assert sum(w['counts'].get('rows',0) for w in prior['windows'] if w['query_index'] in prior_run_indices)==prior['totals'].get('rows',0)
    assert sum(prior['raw_input_type_counts'].values())>=prior['totals'].get('rows',0)
    verified=[]
    for qi,window in enumerate(prior['windows']):
        mid,sub=groups[qi];masses=sub.nm.values[np.isfinite(sub.nm.values)];assert len(masses)
        target=float(np.median(masses))
        assert str(mid)==window['query_id'] and target==window['target_mass'],'Query/order changed'
        _,signature,rows=window_signature(stores,target)
        assert signature==window['stores'],'Prior catalogue window changed'
        assert rows==window['counts'].get('rows',0)
        verified.append(dict(query_index=qi,query_id=str(mid),window_hashes_verified=True,
          candidate_identity_calls=0,rows=rows))
    return prior,verified

def main(args):
    import pyarrow.parquet as pq
    import rdkit
    assert rdkit.__version__=='2026.03.3','Install official RDKit before diagnosis'
    started=time.monotonic();payload=Path(args.payload).resolve();out=Path(args.output_root).resolve()
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((payload/'launch_manifest.json').read_text())
    assert manifest['experiment']=='R68_FULL_MASS_REPAIR' and manifest['n_queries']==20
    inputs=['queries.parquet','reference_mask.json','reference_identity_lookup.parquet','metric_key.py','component_mask.py','public_0480.ipynb']
    for name in inputs:assert sha(payload/name)==manifest['files'][name],name
    assert sha(payload/'public_0480.ipynb')==SOURCE_SHA
    metric=load('metric_key',payload/'metric_key.py')
    install_metric_cache(metric)
    masks=load('component_mask',payload/'component_mask.py');mask=masks.RetrievalMask(payload)
    candidates=[p for p in Path(args.input_root).rglob('chem.py') if 'casmi26-v3-models' in p.parts and p.parent.name=='casmi']
    chem_path=one(candidates,'exact public V3 chemistry helper');assert sha(chem_path)==CHEM_SHA
    chem=load('r68_public_v3_chem',chem_path)
    nb=json.loads((payload/'public_0480.ipynb').read_bytes())
    frozen=base64.b64decode(literal(''.join(nb['cells'][11]['source']),'FROZEN_B64'),validate=True)
    assert hashlib.sha256(frozen).hexdigest()==FROZEN_SHA
    code34=''.join(json.loads(frozen)['cells'][34]['source'])
    v17=literal(code34,'V17_PATCH');assert hashlib.sha256(v17.encode()).hexdigest()==V17_SHA
    fn=one((n for n in ast.parse(v17).body if isinstance(n,ast.FunctionDef) and n.name=='_window_bundle'),'window function')
    stores,headers=load_stores(Path(args.input_root));scope={'np':np,'PPM':10.,'_W':{'pc_stores':stores}}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'exact_public_window_bundle','exec'),scope)
    query=pq.read_table(payload/'queries.parquet',columns=['molecule_id','adduct','precursor_mz'],use_threads=False).to_pandas()
    query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(np.float64),query.adduct.values)
    groups=list(query.groupby('molecule_id',sort=False));assert len(groups)==20
    prior,verified=validate_resume(args.resume_report,payload,inputs,groups,stores)
    cache={};totals=Counter();raw_types=Counter();windows=[];anomalies=[];complete=False;budget_exhausted=False
    records_path=out/'r68_pubchem_invalid_candidates_v3.jsonl'
    assert not records_path.exists(),'Do not overwrite a previous diagnostic'
    try:
        with records_path.open('w',encoding='utf-8') as records:
            for qi in PENDING_ORDER:
                mid,sub=groups[qi]
                masses=sub.nm.values[np.isfinite(sub.nm.values)];assert len(masses)
                target=float(np.median(masses));smiles,priors=scope['_window_bundle'](target)
                segments,window_files,cursor=window_signature(stores,target)
                assert cursor==len(smiles)
                counts=Counter();seg=0
                last_progress=time.monotonic()
                first_unkeyable_logged=False
                for index,s in enumerate(smiles):
                    if time.monotonic()-started>args.max_seconds:raise ControlledBudgetExhausted('CPU diagnostic time limit; incomplete, not validation success')
                    cache_key=(type(s).__name__,s)
                    if cache_key not in cache:cache[cache_key]=inspect_candidate(s,mask,chem,metric)
                    result=cache[cache_key];raw_types[type(s).__name__]+=1
                    if time.monotonic()-last_progress>=30:
                        print('PUBCHEM_WINDOW_DIAG_V3_PROGRESS',qi+1,'/20','row',index+1,'/',len(smiles),
                          'unique',len(cache),'elapsed_seconds',round(time.monotonic()-started,1),flush=True)
                        last_progress=time.monotonic()
                    counts['rows']+=1
                    for field in ('public_parser_would_reject','public_score_key_would_reject','metric_key_none',
                      'mask_unkeyable_assertion','public_metric_key_disagreement','anomaly','possible_adapter_coercion_failure'):
                        counts[field]+=int(result[field])
                    totals['withdrawn_rows']+=int(result['mask_withdrawn'] is True)
                    if result['anomaly']:
                        while index>=segments[seg][1]:seg+=1
                        start,end,store,a=segments[seg]
                        item={k:v for k,v in result.items() if k!='mask_withdrawn'}
                        item.update(query_id=str(mid),query_index=qi,store=store,store_row=a+index-start,
                          smiles=str(s),smiles_sha256=hashlib.sha256(str(s).encode()).hexdigest())
                        records.write(json.dumps(item,allow_nan=False)+'\n');records.flush();anomalies.append(item)
                        if result['mask_unkeyable_assertion'] and not first_unkeyable_logged:
                            compact={k:item[k] for k in ('query_index','store','store_row','reason','smiles_sha256',
                              'raw_input_type','public_parser_would_reject','public_score_key_would_reject',
                              'metric_key_none','possible_adapter_coercion_failure')}
                            compact.update(smiles=item['smiles'][:1000],smiles_truncated=len(item['smiles'])>1000)
                            print('PUBCHEM_FIRST_UNKEYABLE',json.dumps(compact,allow_nan=False),flush=True)
                            first_unkeyable_logged=True
                totals.update(counts)
                windows.append(dict(query_index=qi,query_id=str(mid),target_mass=target,counts=dict(counts),stores=window_files,
                  aligned_prior_names=sorted(priors),prior_shapes={k:list(v.shape) for k,v in priors.items()}))
                print('PUBCHEM_WINDOW_DIAG',qi+1,'/20','rows',len(smiles),'unkeyable',counts['mask_unkeyable_assertion'],flush=True)
        assert sorted([w['query_index'] for w in prior['windows']+windows])==list(range(20))
        complete=True
    except ControlledBudgetExhausted:
        budget_exhausted=True
        print('PUBCHEM_DIAGNOSTIC_BUDGET_EXHAUSTED incomplete results preserved; normal controlled stop',flush=True)
    finally:
        all_windows=sorted(prior['windows']+windows,key=lambda w:w['query_index'])
        committed=Counter()
        for window in all_windows:committed.update(window['counts'])
        report=dict(status='COMPLETE_CPU_DIAGNOSIS' if complete else 'INCOMPLETE_CPU_DIAGNOSIS',
          revision=3,prior_report_sha256=sha(args.resume_report),prior_report_status=prior['status'],
          resume_start_index=18,prior_windows_verified_without_identity_calls=verified,
          planned_processing_order=PENDING_ORDER,completed_processing_order=[w['query_index'] for w in windows],
          priority_reason='only18 and19 remain uncommitted after diagnosticv2',
          budget_exhausted=budget_exhausted,controlled_budget_stop=budget_exhausted,
          stop_reason='all_20_windows_complete' if complete else ('budget_exhausted' if budget_exhausted else 'unexpected_exception'),
          resumed_completed_windows=len(windows),completed_windows=len(all_windows),
          cumulative_complete_window_totals=dict(committed),windows=all_windows,
          cross_run_distinct_smiles_unknown=True,prior_identity_cache_not_persisted=True,
          prior_partial_window_rechecked=True,
          prior_partial_rows_observed=sum(prior['raw_input_type_counts'].values())-prior['totals'].get('rows',0),
          original_metric_key_memoized=True,metric_key_cache=metric.metric_key.cache_info()._asdict(),
          identical_raw_str_calls_reused=True,
          scientific_policy_changed=False,predictions_generated=False,models_loaded=False,gpu_used=False,
          answers_loaded=False,query_identity_mapping_loaded=False,rdkit=rdkit.__version__,python=sys.version,
          elapsed_seconds=time.monotonic()-started,unique_input_smiles_inspected=len(cache),
          totals=dict(totals),raw_input_type_counts=dict(raw_types),stores=headers,raw_fingerprint_not_checked=True,
          source_pins=dict(notebook=SOURCE_SHA,frozen=FROZEN_SHA,v17=V17_SHA,chem=CHEM_SHA),
          input_sha256={n:sha(payload/n) for n in inputs},anomaly_records=len(anomalies),
          anomaly_file=records_path.name,anomaly_sha256=sha(records_path),diagnostic_script_sha256=sha(__file__))
        (out/'r68_pubchem_catalogue_diagnostic_v3.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','stop_reason','completed_windows','unique_input_smiles_inspected','totals','elapsed_seconds')}),flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--payload',required=True)
    parser.add_argument('--input-root',default='/kaggle/input');parser.add_argument('--output-root',default='/kaggle/working')
    parser.add_argument('--resume-report',required=True)
    parser.add_argument('--max-seconds',type=float,default=1500.)
    main(parser.parse_args())

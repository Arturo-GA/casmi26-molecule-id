"""CPU diagnosis of the exact20 query mass windows; no prediction or policy change.

python pubchem_catalogue_preflight.py --payload DIR --input-root /kaggle/input
  --output-root /kaggle/working [--max-seconds 1500]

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

def inspect_candidate(smiles,mask,chem,metric):
    """No broad error suppression: unexpected mask exceptions remain blocking."""
    Chem=chem._rdkit()['Chem']
    raw_parsed=Chem.MolFromSmiles(smiles) if smiles else None
    adapter_string=str(smiles)
    parsed=Chem.MolFromSmiles(adapter_string) if adapter_string else None
    decoded=bytes(smiles).decode('utf-8') if isinstance(smiles,(bytes,np.bytes_)) else None
    decoded_parsed=Chem.MolFromSmiles(decoded) if decoded else None
    public_key=chem.score_key(smiles)
    public_adapter_key=chem.score_key(adapter_string)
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
    cache={};totals=Counter();raw_types=Counter();windows=[];anomalies=[];complete=False
    records_path=out/'r68_pubchem_invalid_candidates.jsonl'
    assert not records_path.exists(),'Do not overwrite a previous diagnostic'
    try:
        with records_path.open('w',encoding='utf-8') as records:
            for qi,(mid,sub) in enumerate(groups):
                masses=sub.nm.values[np.isfinite(sub.nm.values)];assert len(masses)
                target=float(np.median(masses));smiles,priors=scope['_window_bundle'](target)
                segments=[];cursor=0;window_files=[]
                for store in stores:
                    tol=target*10e-6;a=int(np.searchsorted(store['mass'],target-tol,'left'));b=int(np.searchsorted(store['mass'],target+tol,'right'))
                    assert np.all(np.diff(store['mass'][a:b])>=0)
                    segments.append((cursor,cursor+b-a,store['name'],a));cursor+=b-a
                    off=np.asarray(store['off'][a:b+1],np.int64)
                    raw=bytes(store['buf'][int(off[0]):int(off[-1])]) if b>a else b''
                    digest=hashlib.sha256(np.asarray(store['mass'][a:b]).tobytes()+off.tobytes()+raw).hexdigest()
                    window_files.append(dict(store=store['name'],start=a,end=b,rows=b-a,window_mass_offsets_smiles_sha256=digest))
                assert cursor==len(smiles)
                counts=Counter();seg=0
                for index,s in enumerate(smiles):
                    if time.monotonic()-started>args.max_seconds:raise TimeoutError('CPU diagnostic time limit; incomplete, do not infer validation success')
                    cache_key=(type(s).__name__,s)
                    if cache_key not in cache:cache[cache_key]=inspect_candidate(s,mask,chem,metric)
                    result=cache[cache_key];raw_types[type(s).__name__]+=1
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
                totals.update(counts)
                windows.append(dict(query_index=qi,query_id=str(mid),target_mass=target,counts=dict(counts),stores=window_files,
                  aligned_prior_names=sorted(priors),prior_shapes={k:list(v.shape) for k,v in priors.items()}))
                print('PUBCHEM_WINDOW_DIAG',qi+1,'/20','rows',len(smiles),'unkeyable',counts['mask_unkeyable_assertion'],flush=True)
        complete=True
    finally:
        report=dict(status='COMPLETE_CPU_DIAGNOSIS' if complete else 'INCOMPLETE_CPU_DIAGNOSIS',
          scientific_policy_changed=False,predictions_generated=False,models_loaded=False,gpu_used=False,
          answers_loaded=False,query_identity_mapping_loaded=False,rdkit=rdkit.__version__,python=sys.version,
          elapsed_seconds=time.monotonic()-started,completed_windows=len(windows),unique_input_smiles_inspected=len(cache),
          totals=dict(totals),raw_input_type_counts=dict(raw_types),windows=windows,stores=headers,raw_fingerprint_not_checked=True,
          source_pins=dict(notebook=SOURCE_SHA,frozen=FROZEN_SHA,v17=V17_SHA,chem=CHEM_SHA),
          input_sha256={n:sha(payload/n) for n in inputs},anomaly_records=len(anomalies),
          anomaly_file=records_path.name,anomaly_sha256=sha(records_path),diagnostic_script_sha256=sha(__file__))
        (out/'r68_pubchem_catalogue_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','completed_windows','unique_input_smiles_inspected','totals','elapsed_seconds')}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--payload',required=True)
    parser.add_argument('--input-root',default='/kaggle/input');parser.add_argument('--output-root',default='/kaggle/working')
    parser.add_argument('--max-seconds',type=float,default=1500.)
    main(parser.parse_args())

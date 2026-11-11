"""Compute the pinned public Engine2 ONCE on R69; stop before PubChem/Engine1."""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
os.environ.update(PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
import argparse
import glob
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from producer_preflight import check,extract,prepare_cells,emitted_sources,SOURCE_SHA,FROZEN_SHA,CELLS

N_QUERIES=40

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def verify_payload(payload):
    manifest=read(payload/'launch_manifest.json')
    assert manifest['experiment']=='R69_FRESH_MASS_CONFIRMATION' and manifest['stage']=='ENGINE2_PRODUCER'
    assert manifest['n_queries']==40 and manifest['source_sha256']==SOURCE_SHA
    assert manifest['labels_uploaded'] is False and manifest['private'] is True
    assert manifest['hard_timeout_seconds']==12600
    for name,digest in manifest['files'].items():
        assert Path(name).name==name and sha(payload/name)==digest,('Payload mismatch',name)
    required={'public_0480.ipynb','queries.parquet','sample.csv','reference_mask.json',
              'reference_identity_lookup.parquet','component_mask.py','engine2_mask.py',
              'legacy_mask.py','metric_key.py','sitecustomize.py','producer_preflight.py','engine2_producer.py'}
    assert required<=set(manifest['files']),'Incomplete producer manifest'
    forbidden=('engine2_cached','engine2_cache_freeze','answers','curator_private')
    assert not any(any(word in name.lower() for word in forbidden) for name in manifest['files']), 'Producer cannot carry an old cache or answer table'
    mask=read(payload/'reference_mask.json')
    assert mask['query_count']==40 and mask['withdrawn_count']==24
    assert mask['query_to_identity_mapping_included'] is False and mask['allow_legitimate_generated_targets'] is True
    return manifest

def validate_inputs(payload,source_payload=None):
    import pandas as pd
    import numpy as np
    import pyarrow.parquet as pq
    columns=pq.read_schema(payload/'queries.parquet').names
    required={'molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','precursor_mz',
              'adduct','ionization_mode','collision_energy_ev','instrument_type'}
    assert required<=set(columns),'Missing Engine2 input features: '+str(sorted(required-set(columns)))
    assert not set(columns)&{'smiles','canonical_smiles','inchikey','inchikey14','molecular_formula','answer','target_smiles','identity_group','scaffold_group'},'Identity-bearing query column'
    query=pd.read_parquet(payload/'queries.parquet',columns=sorted(required))
    sample=pd.read_csv(payload/'sample.csv',dtype=str,keep_default_na=False)
    assert list(sample)==['molecule_id','smiles'] and sample.molecule_id.is_unique
    assert len(sample)==40 and query.molecule_id.astype(str).nunique()==40
    assert set(query.molecule_id.astype(str))==set(sample.molecule_id)
    assert query.spectrum_id.astype(str).is_unique and len(query)>=40
    assert query.molecule_id.notna().all() and query.spectrum_id.notna().all()
    assert np.isfinite(query.precursor_mz.astype(float)).all() and (query.precursor_mz.astype(float)>0).all()
    assert set(query.ionization_mode.astype(str))<={'positive','negative'}
    for name in ('adduct','instrument_type'):
        assert query[name].notna().all() and query[name].astype(str).str.len().gt(0).all(),name
    for row in query.itertuples(index=False):
        mz=np.asarray(row.ms2_mzs,dtype=float);intensity=np.asarray(row.ms2_normalized_intensities,dtype=float)
        assert mz.ndim==intensity.ndim==1 and len(mz)==len(intensity)>0,'Peak array shape mismatch'
        assert np.isfinite(mz).all() and np.isfinite(intensity).all() and (mz>0).all() and (intensity>=0).all(),'Nonfinite/invalid peaks'
        assert np.any(intensity[mz<=float(row.precursor_mz)+2.]>0),'No usable observed peaks'
    from producer_preflight import neutral_mass_helper
    neutral=neutral_mass_helper(payload if source_payload is None else source_payload)
    masses=[]
    for mid,sub in query.groupby('molecule_id',sort=True):
        values=neutral(sub.precursor_mz.values.astype(np.float64),sub.adduct.astype(str).values)
        valid=values[np.isfinite(values)]
        assert len(valid)>0 and float(np.median(valid))>0,'No positive finite public neutral mass'
        masses.append(dict(query_id=str(mid),target_mass=float(np.median(valid)),valid_adduct_records=len(valid),spectra=len(sub)))
    query.attrs['engine2_neutral_mass_audit']=masses
    return query,sample

def bind_assets(train,input_root=Path('/kaggle/input'),expected=None,historical_partial=None):
    """Match public Engine2's actual path resolution, hash assets before inference.

    These are full observed content bindings unless optional prior hashes are
    supplied. Do not claim a historical checksum comparison when none exists.
    No pickle/checkpoint is deserialized in this function.
    """
    input_root=Path(input_root)
    def find(name):
        hits=glob.glob(os.path.join(str(input_root),'**',name),recursive=True)
        assert hits,'Missing Engine2 asset: '+name
        return Path(sorted(hits,key=len)[0])
    paths={'train':Path(train)}
    for prefix,marker,names in (
        ('coconut','coco_fp.npy',('coco_fp.npy','coco_mass.npy','coco_meta.pkl','fp_bits.npy')),
        ('bio',os.path.join('casmi-chebi-lmsd-structures','bio_fp.npy'),('bio_fp.npy','bio_mass.npy','bio_meta.pkl')),
        ('pubchemlite',os.path.join('casmi26-pubchemlite-cc0-candidate-fingerprints','pubchemlite_fp.npy'),('pubchemlite_fp.npy','pubchemlite_mass.npy','pubchemlite_meta.pkl'))):
        directory=find(marker).parent
        for name in names:paths[prefix+'/'+name]=directory/name
    for name in ('sim_rank_rows_nofp.npz','rank_train.npz'):paths['ranker/'+name]=find(name)
    models=sorted(p for p in glob.glob(str(input_root/'**'/'fp_*.pt'),recursive=True) if 'casmi26-fp-models-v2' in p)
    assert models and any('merged' in Path(p).name for p in models) and any('merged' not in Path(p).name for p in models),'Missing public FP model channel'
    assert len({Path(p).name for p in models})==len(models),'Duplicate FP checkpoint names'
    for p in models:paths['fp/'+Path(p).name]=Path(p)
    assets={name:dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)) for name,path in paths.items()}
    if expected is not None:
        assert set(expected)==set(assets),'Asset roster drift'
        for name,entry in assets.items():assert entry['sha256']==expected[name],('Asset changed',name)
    partial=historical_partial or {}
    assert set(partial)<=set(assets),'Unknown historical asset binding'
    for name,digest in partial.items():assert assets[name]['sha256']==digest,('Historical Engine2 asset changed',name)
    return dict(status='PASS_ENGINE2_INPUT_BINDINGS',assets=assets,fp_model_paths=models,
                historical_hashes_verified=expected is not None,historical_full_roster_verified=expected is not None,
                historical_partial_verified_keys=sorted(partial),historical_partial_pins=partial,fp_models=len(models),
                arrays_or_checkpoints_deserialized=False,answer_ledger_loaded=False)

def execute_cells(cells,scope,root,*,executor=exec):
    """Ordered production source chain; injectable executor is for CPU fixtures only."""
    ledger=[]
    for number in CELLS:
        row=cells[number]
        ledger.append({k:row[k] for k in ('cell','original_sha256','executed_sha256')})
        save(root/'engine2_executed_cells.json',ledger)
        print('R69 ENGINE2 CELL',number,'START',flush=True)
        executor(compile(row['code'],f'pipeline_cell_{number}','exec'),scope)
        if number==26:scope['COMP']=os.environ['R69_COMP']
        if number==30:
            assert scope['IS_RERUN'] and scope['COMP']==os.environ['R69_COMP'],'Refuse smoke/truncated input'
            assert scope['_te'].molecule_id.astype(str).nunique()==40
        print('R69 ENGINE2 CELL',number,'DONE',flush=True)
    assert ledger[-1]['cell']==32
    return ledger

def finish(payload,root,scope,preflight,bindings,query,sample,elapsed):
    from engine2_mask import audit_engine2_coverage
    from component_mask import RetrievalMask
    coverage=audit_engine2_coverage(dict(te=query,ENG=scope['ENG']),root/'r68_engine2_mask.json')
    assert coverage['queries']==40
    mask_receipt=read(root/'r68_engine2_mask.json')
    assert len(mask_receipt['record_checks'])==40 and all(r['neural_logits_available'] for r in mask_receipt['record_checks'])
    assert mask_receipt['mask_sha256']==sha(payload/'reference_mask.json')
    assert mask_receipt['lookup_sha256']==sha(payload/'reference_identity_lookup.parquet')
    assert scope['rr'].returncode==0
    assert read(root/'eng_lists.json')==scope['ENG']
    mask=RetrievalMask(payload);count=0
    for data in scope['ENG'].values():
        assert set(data)=={'smiles','keys'} and 1<=len(data['smiles'])==len(data['keys'])<=40
        assert len(set(data['keys']))==len(data['keys'])
        assert not any(mask.forbidden(str(s)) for s in data['smiles'])
        count+=len(data['smiles'])
    ledger=read(root/'engine2_executed_cells.json');assert ledger==preflight['cells']
    for name,digest in preflight['emitted_source_sha256'].items():assert sha(root/'eng'/name)==digest,name
    # Optional public-pool failure must not silently change this full-base component.
    assert '+ PubChemLite CC0 ' in scope['rr'].stdout and 'PubChemLite CC0 skipped:' not in scope['rr'].stdout,'Public pool branch incomplete'
    save(root/'engine2_inputs.json',dict(query_sha256=sha(payload/'queries.parquet'),sample_sha256=sha(payload/'sample.csv'),
        mask_sha256=sha(payload/'reference_mask.json'),lookup_sha256=sha(payload/'reference_identity_lookup.parquet'),
        queries=40,spectra=len(query),sample_id_order=sample.molecule_id.tolist(),asset_bindings=bindings))
    names=['eng_lists.json','r68_engine2_mask.json','engine2_executed_cells.json','engine2_source_preflight.json',
           'engine2_inputs.json','engine2_query_input_audit.json','engine2_asset_bindings.json','engine2_child.log']+['eng/'+name for name in preflight['emitted_source_sha256']]
    report=dict(status='COMPLETE_NEW_SINGLE_ORIGIN_ENGINE2',execution_mode='NEW_SINGLE_ORIGIN_COMPUTATION',
        source_sha256=SOURCE_SHA,frozen_sha256=FROZEN_SHA,payload_manifest_sha256=sha(payload/'launch_manifest.json'),
        producer_sha256=sha(payload/'engine2_producer.py'),files={n:sha(root/n) for n in names},
        query_sha256=sha(payload/'queries.parquet'),sample_sha256=sha(payload/'sample.csv'),
        mask_sha256=sha(payload/'reference_mask.json'),lookup_sha256=sha(payload/'reference_identity_lookup.parquet'),
        queries=40,n_queries=40,spectra=len(query),coverage=coverage,exported_candidates=count,
        computed_this_run=True,old_engine2_cache_used=False,single_origin=True,
        cross_run_equality_tested=False,selection_by_outcome=False,public_ranker_refit_executed=True,
        experimental_training=False,public_training_data_loaded=True,answer_ledger_loaded=False,
        query_to_identity_mapping_loaded=False,stopped_after_cell=32,pubchem_executed=False,engine1_executed=False,
        cpu_threads=1,seconds=elapsed)
    save(root/'engine2_complete.json',report)
    return report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('payload');parser.add_argument('--root',default='/kaggle/working')
    args=parser.parse_args();payload=Path(args.payload).resolve();root=Path(args.root).resolve()
    assert root==Path('/kaggle/working'),'Pinned emitted paths require /kaggle/working'
    assert not os.environ.get('CASMI_LOCAL') and not os.environ.get('INC_PANEL')
    for name in ('eng','eng_lists.json','r68_engine2_mask.json','engine2_complete.json'):
        assert not (root/name).exists(),'Refusing existing Engine2 output: '+name
    started=time.monotonic();manifest=verify_payload(payload)
    sys.path.insert(0,str(payload));os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    # Preflight before queries, RDKit installation, public models or CUDA context.
    preflight=check(payload,root/'engine2_source_preflight.json')
    query,sample=validate_inputs(payload)
    assert len(query)==manifest['n_spectra'],'Panel spectrum count differs'
    save(root/'engine2_query_input_audit.json',dict(status='PASS_QUERY_SCHEMA_AND_PUBLIC_NEUTRAL_MASS',queries=40,
        spectra=len(query),records=query.attrs['engine2_neutral_mass_audit'],answer_ledger_loaded=False))
    comp=root/'r69_comp';comp.mkdir(exist_ok=False)
    trains=[p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda-CASMI26-molecule-id-mass-spectra' in str(p)]
    assert len(trains)==1,'Expected exactly one competition train'
    (comp/'train.parquet').symlink_to(trains[0]);shutil.copyfile(payload/'queries.parquet',comp/'test.parquet');shutil.copyfile(payload/'sample.csv',comp/'sample_submission.csv')
    os.environ.update(R69_COMP=str(comp),R68_PAYLOAD=str(payload),R68_MASK_AUDIT_DIR=str(root),
                      CASMI_TEST_PATH=str(comp/'test.parquet'),CASMI_SAMPLE_PATH=str(comp/'sample_submission.csv'))
    historical=manifest['engine2_historical_partial_pins']
    assert set(historical)=={'train','ranker/rank_train.npz','ranker/sim_rank_rows_nofp.npz'}
    bindings=bind_assets(trains[0],expected=manifest.get('engine2_expected_assets'),historical_partial=historical)
    save(root/'engine2_asset_bindings.json',bindings)
    scope={'__name__':'r69_engine2_producer'};os.chdir(root)
    cells=prepare_cells(extract(payload))
    try:execute_cells(cells,scope,root)
    finally:
        if 'rr' in scope:
            (root/'engine2_child.log').write_text(scope['rr'].stdout+'\nSTDERR\n'+scope['rr'].stderr,encoding='utf-8')
    report=finish(payload,root,scope,preflight,bindings,query,sample,time.monotonic()-started)
    print('R69 ENGINE2 COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()

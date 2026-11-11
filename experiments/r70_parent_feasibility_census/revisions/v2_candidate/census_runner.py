"""Query-only analogue census: exact library/search, no neural models or products.

Uses the original .480 grammar only to test mass reachability. Compatibility is
not reaction-site feasibility, answer recovery, a prediction, or a quality score.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse,ast,base64,collections,hashlib,importlib.util,json,math,shutil,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from parent_parity import compare_parents
sys.dont_write_bytecode=True
pa.set_cpu_count(1);pa.set_io_thread_count(1)

SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA='d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
CELL36_SHA='1f44bd53cc758cd193be061ff57d670efac8466aea7faed35cd3b971f17f29af'
CELL39_SHA='ebe44703116a65f5851684e22b46b836ff1b4bed38df927b78780e77e7ad9ace'
CODE_MANIFEST_SHA='e64b960037769971e146a35932e29ed3f042de1716e4dbe281ebd84a7cfc3b6a'
ENGINE_SHA='d914bf9d5eb56cfff434b5d53a4d55881b97697aa834a627d9932a4f8c650d27'
PATCHED_ENGINE_SHA='e4943fb26a8141f47ea95e744910c2d0f4746e36e72ef43e3263e7f327cfc0b5'
TRAIN_SHA='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
TRACE_SHA='e713bcce82b0e1a37509a91683e47f56b1b2608794cc48b7f477b60236d0018a'
MASK_REPORT_SHA='5150c4f7fb6124f8e7560541cce0f614b737e2600129c840b15115d8b08fe29b'
INPUT_PINS={
 'queries.parquet':'1d702283330e81846661ee46b0f3b47fad69b594e394f94fbedd018f345041fa',
 'sample.csv':'4c3f9760e90230b240f87a6a969ea801da10239c2b652e9481010c5fa785b610',
 'safe_manifest.json':'90af75dde237d51e6efc4f8a0cfe79d13dc1a86e20e658b8de1b4aeb5d2fde08',
 'reference_mask.json':'bd5467c3ab30c116e243c9d808b1de93bb55d578898489ba2f12eb0e2b7b06cf',
 'reference_identity_lookup.parquet':'226de34b0f85317a3c40bcd73ad5167f72af24775f717d23a44d02e157c1cdf9',
 'component_mask.py':'1ab9ab6138350ed7ae4805867440f8ddfb0b63e13eea1a23a345c98c6326879d',
 'legacy_mask.py':'95faebdc941e120fcf5c46142f5f38bc16f65f9bde8d334c8c9cc28f30c73557',
 'metric_key.py':'1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681',
 'public_0480.ipynb':SOURCE_SHA,
}
EXPECTED_COUNTS=dict(main_rows=2533641,external_rows=2534392,external_peaks=132981538,removed_rows=5967)

class BudgetExhausted(Exception):pass

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def one(values,label):
    values=list(values);assert len(values)==1,(label,len(values));return values[0]

def literal(code,name):
    return one((ast.literal_eval(n.value) for n in ast.parse(code).body if isinstance(n,ast.Assign)
      and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name),name)

def source_preflight(path):
    """Compile only the pinned external-library helpers; never execute notebook cells."""
    assert sha(path)==SOURCE_SHA
    nb=json.loads(Path(path).read_bytes())
    raw=base64.b64decode(literal(''.join(nb['cells'][11]['source']),'FROZEN_B64'),validate=True)
    assert hashlib.sha256(raw).hexdigest()==FROZEN_SHA
    frozen=json.loads(raw);code36=''.join(frozen['cells'][36]['source']);code39=''.join(frozen['cells'][39]['source'])
    assert hashlib.sha256(code36.encode()).hexdigest()==CELL36_SHA
    assert hashlib.sha256(code39.encode()).hexdigest()==CELL39_SHA
    names={'_build_external_reference_cache','_external_reference_library'}
    functions=[n for n in ast.parse(code36).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions}==names
    compiled=compile(ast.Module(body=functions,type_ignores=[]),'exact_frozen_library_helpers','exec')
    pins=literal(code36,'_EXTERNAL_REFERENCE_PINS')
    assert pins['added_rows']==751 and pins['added_keys']==469 and pins['structure_rows']==275810
    # Source-level invariants for the small query preparation reproduced below.
    assert "te.groupby('molecule_id', sort=False)" in code39
    assert 'target = float(np.median(nms))' in code39 and 'for r in sub.itertuples():' in code39
    assert 'ce=float(ce_arr.mean()) if len(ce_arr) else np.nan' in code39
    return compiled,pins,dict(notebook_sha256=SOURCE_SHA,frozen_sha256=FROZEN_SHA,
      external_library_cell_sha256=CELL36_SHA,query_loop_cell_sha256=CELL39_SHA,
      notebook_cells_executed=False,extracted_functions=sorted(names))

def prepare_spectra(sub):
    """Verbatim field construction from frozen cell39, before Engine.run's [:16]."""
    spectra=[]
    for r in sub.itertuples():
        ce=r.collision_energy_ev
        ce_arr=np.atleast_1d(np.asarray(ce,dtype=float)) if ce is not None else np.zeros(0)
        spectra.append(dict(mz=np.asarray(r.ms2_mzs,np.float64),it=np.asarray(r.ms2_normalized_intensities,np.float64),
          mode=1 if r.ionization_mode=='positive' else -1,adduct=r.adduct,prec=float(r.precursor_mz),
          ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return spectra

def census_query(analogs,target,library,cfg,matching,expected,mask):
    """No reactions, model scoring or answers. Return exported neighbours and parity."""
    assert len(analogs)<=cfg.n_analog==100
    assert all(float(analogs[i][1])>=float(analogs[i+1][1]) for i in range(len(analogs)-1))
    assert len({int(a[0]) for a in analogs})==len(analogs),'Duplicate structure SID'
    tol=max(cfg.gen_tol_da,float(target)*cfg.ppm_win*1e-6)
    rows=[]
    for rank,(sid,sim,shift,is_np) in enumerate(analogs,1):
        sid=int(sid);sim=float(sim);shift=float(shift)
        mass=float(library.struct_mass[sid]);delta=float(target)-mass
        assert all(math.isfinite(v) for v in (sim,shift,mass,delta,tol)) and mass>0
        assert shift==delta,'Shift mass differs from structure mass'
        key=str(library.struct_key[sid]);smiles=str(library.struct_smiles[sid])
        assert not mask.forbidden(smiles,key),'Forbidden reference in retrieved neighbours'
        combos=matching(delta,tol,max_steps=2)
        rows.append(dict(rank=rank,sid=sid,library_key=key,parent_smiles=smiles,
          similarity=sim,mass=mass,shift=shift,delta_da=delta,tol_da=tol,is_np=bool(is_np),
          n_matching_combos=len(combos),matching_combos=[list(c) for c in combos],
          passes_similarity=bool(sim>=cfg.gen_min_sim)))
    original=[r for r in rows if r['passes_similarity']][:cfg.gen_n_analog]
    proposed=[r for r in rows if r['passes_similarity'] and r['n_matching_combos']>0][:cfg.gen_n_analog]
    assert len(expected['parents'])<=len(original)
    assert len(rows)==expected['analog_count']==100
    assert float(expected['target_mass'])==float(target)
    parity=compare_parents(original,expected,max_per_parent=cfg.gen_max_per_parent)
    old_ids=[r['sid'] for r in original];new_ids=[r['sid'] for r in proposed]
    old_set=set(old_ids);new_set=set(new_ids);visited={p['sid'] for p in expected['parents']}
    for row in rows:
        row.update(selected_original=row['sid'] in old_set,selected_hypothetical=row['sid'] in new_set,
          historical_parent_visited=row['sid'] in visited)
    replacements=[r for r in proposed if r['sid'] not in old_set]
    later=[r for r in rows if r['rank']>cfg.gen_n_analog and r['passes_similarity'] and r['n_matching_combos']>0]
    return dict(analogs=rows,original_selected_sids=old_ids,hypothetical_selected_sids=new_ids,
      original_without_mass_combinations=sum(r['n_matching_combos']==0 for r in original),
      original_feasible_selected=sum(r['n_matching_combos']>0 for r in original),
      hypothetical_feasible_selected=len(proposed),later_compatible_count=len(later),
      replacements_available=len(replacements),replacement_ranks=[r['rank'] for r in replacements],
      selection_changes=old_ids!=new_ids,has_replacement_beyond_top6=bool(replacements),
      **parity,historical_parity_pass=True,
      historical_accepted_total_cap_reached=expected['accepted_total_cap_reached'])

def forbidden_operation(*args,**kwargs):
    raise RuntimeError('Census forbids model loading, full inference and product generation')

def main(args):
    import rdkit
    assert rdkit.__version__=='2026.03.3','Official wheel must be installed before runner'
    assert 0<float(args.max_seconds)<=1800
    started=time.monotonic();payload=Path(args.payload).resolve(strict=True);out=Path(args.output_root).resolve()
    out.mkdir(parents=True,exist_ok=True);manifest_path=payload/'r70_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    assert manifest['experiment']=='R70_PARENT_FEASIBILITY_CENSUS' and manifest['n_queries']==40 and manifest['n_spectra']==137
    assert manifest['labels_uploaded'] is False and manifest['query_truth_mapping_uploaded'] is False
    assert manifest['expected_historical_parent_records']==235
    for name,value in manifest['files'].items():
        assert Path(name).name==name,'Only flat manifest files allowed'
        assert sha(payload/name)==value,name
    for name,value in INPUT_PINS.items():assert sha(payload/name)==value,name
    expected=json.loads((payload/'expected_parents.json').read_text())
    assert expected['trace_sha256']==TRACE_SHA and expected['mask_report_sha256']==MASK_REPORT_SHA
    expected_rows=expected['queries'];assert len(expected_rows)==40
    expected_by_id={r['query_id']:r for r in expected_rows};assert len(expected_by_id)==40
    assert sum(len(r['parents']) for r in expected_rows)==235
    source_compiled,external_pins,source_receipt=source_preflight(payload/'public_0480.ipynb')
    os.chdir(out);os.environ.update(R61_PAYLOAD=str(payload),R68_PAYLOAD=str(payload),R61_AUDIT_DIR=str(out),
      NUMBA_CACHE_DIR=str(out/'numba_cache'))
    assert not (out/'work').exists() and not (out/'r70_v4code').exists(),'No partial-cache reuse or automatic rerun'
    work=out/'work';work.mkdir();(out/'numba_cache').mkdir(exist_ok=False)
    if str(payload) not in sys.path:sys.path.insert(0,str(payload))
    input_root=Path(args.input_root)
    model_dir=one((p.parent for p in input_root.rglob('MANIFEST.json')
      if p.parent.name=='casmi26-v4b-models'),'V4 source manifest')
    assert sha(model_dir/'MANIFEST.json')==CODE_MANIFEST_SHA
    code_manifest=json.loads((model_dir/'MANIFEST.json').read_text())
    runtime_code=out/'r70_v4code';runtime_code.mkdir()
    code_bindings={}
    for relative,digest in code_manifest['files'].items():
        if not relative.startswith('code/'):continue
        original=model_dir/relative;assert sha(original)==digest,relative
        dest=runtime_code/Path(relative).relative_to('code');dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original,dest);code_bindings[relative]=digest
    engine_path=runtime_code/'casmi/engine.py';assert sha(engine_path)==ENGINE_SHA
    engine_source=engine_path.read_bytes().decode()
    old='ad = max(set(adducts), key=adducts.count)';new='ad = max(adducts, key=adducts.count)'
    assert engine_source.count(old)==1
    engine_path.write_bytes(engine_source.replace(old,new).encode());assert sha(engine_path)==PATCHED_ENGINE_SHA
    assert not any(name=='casmi' or name.startswith('casmi.') for name in sys.modules),'CASMI already imported from another source'
    sys.path.insert(0,str(runtime_code))
    import torch
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    torch.load=forbidden_operation
    from casmi import chem,derive,fpnet
    from casmi.build import build_spec_cache
    from casmi.library import Library
    from casmi.engine import Engine,EngineCfg
    fpnet.ModelBank=forbidden_operation
    derive.derive=forbidden_operation;derive.apply_transform=forbidden_operation
    from component_mask import RetrievalMask
    mask=RetrievalMask(payload)
    assert not derive._RXN,'Reaction objects should not have been constructed'
    source_receipt.update(code_manifest_sha256=CODE_MANIFEST_SHA,original_engine_sha256=ENGINE_SHA,
      executed_engine_sha256=PATCHED_ENGINE_SHA,code_files=code_bindings,original_grammar=True,
      models_blocked=True,generation_blocked=True)
    paths={};phase='sources';records=[];error=None;budget_stop=False;parity_count=0
    list_path=out/'r70_analogs.jsonl';summary_path=out/'r70_census.json'
    attempts_path=out/'r70_parent_attempts.jsonl'
    assert not attempts_path.exists()
    assert not list_path.exists() and not summary_path.exists() and not (out/'r70_complete.json').exists()
    def check_budget():
        if time.monotonic()-started>args.max_seconds:raise BudgetExhausted('Census deadline reached')
    def progress(name):
        nonlocal phase
        phase=name;print('R70_STAGE',name,'elapsed_seconds',round(time.monotonic()-started,2),flush=True);check_budget()
    try:
        progress('bind_library_inputs')
        train=one((p for p in input_root.rglob('train.parquet') if 'enveda-CASMI26-molecule-id-mass-spectra' in str(p)),'official train')
        assert sha(train)==TRAIN_SHA
        paths['train']=dict(path=str(train),sha256=TRAIN_SHA,bytes=train.stat().st_size)
        for name,digest in external_pins['base_files'].items():
            path=one(input_root.rglob(name),name);assert sha(path)==digest
            (work/name).symlink_to(path)
            paths[name]=dict(path=str(path),sha256=digest,bytes=path.stat().st_size)
        external_dir=one((p.parent for p in input_root.rglob('external_delta.parquet')
          if p.parent.name=='external_reference_spectra'),'external reference directory')
        paths['external_files']={name:dict(path=str(external_dir/name),sha256=sha(external_dir/name))
          for name in external_pins['files']}
        assert {k:v['sha256'] for k,v in paths['external_files'].items()}==external_pins['files']
        progress('build_original_spectrum_cache')
        build_spec_cache(str(train),str(work))
        progress('build_external_cache')
        scope={'__name__':'r70_exact_library_setup'};exec(source_compiled,scope)
        state=scope['_build_external_reference_cache'](work,external_dir.parent,external_pins)
        assert state['path'] is not None and state['error'] is None,'Original external cache failed'
        assert state['base_rows']==2539608 and state['added']==751 and state['keys']==469
        scope['_EXTERNAL_REFERENCE_STATE']=state
        progress('mask_original_and_external_caches')
        mask.mask_caches(scope)
        rec=mask.report['reference_caches']
        assert rec['identities_removed']==24 and rec['train_structure_rows']==275810
        assert rec['main']['rows_after']==EXPECTED_COUNTS['main_rows']
        assert rec['external']['rows_after']==EXPECTED_COUNTS['external_rows']
        assert rec['external']['retained_peaks']==EXPECTED_COUNTS['external_peaks']
        assert rec['main']['removed']==rec['external']['removed']==EXPECTED_COUNTS['removed_rows']
        assert rec['main']['remaining_forbidden']==rec['external']['remaining_forbidden']==0
        progress('load_exact_library_and_representatives')
        library=scope['_external_reference_library'](state)
        assert state['error'] is None and len(library.sid)==EXPECTED_COUNTS['external_rows']
        assert len(library.mz)==EXPECTED_COUNTS['external_peaks']
        cfg=EngineCfg(generate=True);assert cfg.max_query_spectra==16 and cfg.n_analog==100
        assert cfg.gen_n_analog==6 and cfg.gen_min_sim==.3 and cfg.gen_max_per_parent==60 and cfg.gen_max_total==150
        engine=Engine(library,None,None,cfg,bank=None)
        engine.run=forbidden_operation;engine.generate=forbidden_operation
        # No model bank, pool or train fingerprints are needed by this exact method.
        assert engine.bank is None and engine.pool is None and engine.train_fp is None
        progress('prepare_query_only_inputs')
        columns=['molecule_id','adduct','precursor_mz','collision_energy_ev','ms2_mzs','ms2_normalized_intensities','ionization_mode']
        query=pq.read_table(payload/'queries.parquet',columns=columns,use_threads=False).to_pandas()
        assert len(query)==137
        query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(np.float64),query.adduct.values)
        assert np.isfinite(query.nm.values).all() and (query.nm.values>0).all()
        groups=list(query.groupby('molecule_id',sort=False));assert len(groups)==40
        assert [str(mid) for mid,_ in groups]==[r['query_id'] for r in expected_rows],'Historical query order changed'
        with list_path.open('w',encoding='utf-8') as handle:
            for qi,(mid,sub) in enumerate(groups):
                progress('analogs_'+str(qi+1)+'_of40')
                target=float(np.median(sub.nm.values[np.isfinite(sub.nm.values)]))
                spectra=prepare_spectra(sub)[:cfg.max_query_spectra]
                t=time.monotonic();analogs=engine.analogs(spectra,target)
                # Preserve all retrieved neighbors before historical parity assertions.
                attempt=dict(query_id=str(mid),query_index=qi,target_mass=target,
                  n_spectra_used=len(spectra),neighbors=[dict(rank=rank,sid=int(a[0]),
                    similarity=float(a[1]),shift=float(a[2]),is_np=bool(a[3]),
                    mass=float(library.struct_mass[int(a[0])]))
                    for rank,a in enumerate(analogs,1)])
                with attempts_path.open('a',encoding='utf-8') as attempts:
                    attempts.write(json.dumps(attempt,allow_nan=False)+'\n');attempts.flush()
                result=census_query(analogs,target,library,cfg,derive.matching_transforms,expected_by_id[str(mid)],mask)
                record=dict(query_id=str(mid),query_index=qi,target_mass=target,n_spectra=len(sub),
                  n_spectra_used=len(spectra),seconds=time.monotonic()-t,**result)
                handle.write(json.dumps(record,allow_nan=False)+'\n');handle.flush()
                records.append(record);parity_count+=result['historical_parent_records_verified']
                assert not derive._RXN,'Mass-only census unexpectedly created reactions'
                print('R70_QUERY_COMPLETE',qi+1,'/40','parity',parity_count,'new_feasible_slots',result['replacements_available'],flush=True)
                check_budget()
        assert len(records)==40 and parity_count==235
    except BudgetExhausted:
        budget_stop=True
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=str(exc),phase=phase)
        raise
    finally:
        complete=len(records)==40 and parity_count==235 and error is None and not budget_stop
        replacement_queries=sum(r['has_replacement_beyond_top6'] for r in records)
        selected_parents=[p for r in records for p in r['analogs'] if p['selected_original']]
        proposed_parents=[p for r in records for p in r['analogs'] if p['selected_hypothetical']]
        status='COMPLETE_QUERY_ONLY_PARENT_CENSUS' if complete else 'INCOMPLETE_QUERY_ONLY_PARENT_CENSUS'
        report=dict(status=status,queries=len(records),expected_queries=40,spectra=137,
          historical_parent_records_verified=parity_count,expected_historical_parent_records=235,
          historical_parity_pass=complete,
          historical_parity_contract='exact positions or explicit internal exact-score tie equivalence',
          positional_exact_queries=sum(r['historical_positional_parity'] for r in records),
          tie_equivalent_queries=sum(r['historical_tie_equivalence'] for r in records),
          analogs=sum(len(r['analogs']) for r in records),
          original_selected_parents=len(selected_parents),hypothetical_selected_parents=len(proposed_parents),
          original_selected_without_combinations=sum(p['n_matching_combos']==0 for p in selected_parents),
          queries_with_replacement_beyond_top6=replacement_queries,
          queries_with_original_zero_feasible=sum(r['original_feasible_selected']==0 for r in records),
          original_zero_feasible_now_nonzero=sum(r['original_feasible_selected']==0 and r['hypothetical_feasible_selected']>0 for r in records),
          replacement_slots=sum(r['replacements_available'] for r in records),
          later_compatible_neighbors=sum(r['later_compatible_count'] for r in records),
          resource_gate=dict(passed=bool(complete and replacement_queries>=8),threshold_queries=8,
            observed_queries=replacement_queries,meaning='scope for a later fresh-panel comparison; not molecular accuracy'),
          error=error,controlled_budget_stop=budget_stop,phase=phase,elapsed_seconds=time.monotonic()-started,
          source_sha256=SOURCE_SHA,source_receipt=source_receipt,mounted_inputs=paths,
          payload_manifest_sha256=sha(manifest_path),input_sha256={n:sha(payload/n) for n in INPUT_PINS},
          expected_parents_sha256=sha(payload/'expected_parents.json'),trace_sha256=TRACE_SHA,mask_report_sha256=MASK_REPORT_SHA,
          reference_mask_audit=mask.report,cpu_threads=1,arrow_cpu_threads=pa.cpu_count(),arrow_io_threads=pa.io_thread_count(),
          rdkit=rdkit.__version__,python=sys.version,numpy_version=np.__version__,models_loaded=False,gpu_used=False,generation_executed=False,
          labels_loaded=False,query_strata_loaded=False,accuracy_computed=False,predictions_generated=False,submission=False,
          development_panel_previously_evaluated=True,independent_confirmation=False,
          original_grammar=True,scientific_caps_changed=False,runner_sha256=sha(__file__))
        summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        if complete:
            done={k:report[k] for k in ('status','queries','spectra','historical_parent_records_verified',
              'payload_manifest_sha256','source_sha256','models_loaded','gpu_used','generation_executed','labels_loaded','submission')}
            done.update(files={p.name:sha(p) for p in (list_path,summary_path,attempts_path)},resource_gate=report['resource_gate'],
              elapsed_seconds=report['elapsed_seconds'],runner_sha256=sha(__file__),
              positional_exact_queries=report['positional_exact_queries'],
              tie_equivalent_queries=report['tie_equivalent_queries'],
              historical_parity_contract=report['historical_parity_contract'])
            (out/'r70_complete.json').write_text(json.dumps(done,indent=2)+'\n',encoding='utf-8')
        print('R70_CENSUS_REPORT',json.dumps({k:report[k] for k in ('status','queries','historical_parent_records_verified',
          'queries_with_replacement_beyond_top6','resource_gate','controlled_budget_stop','elapsed_seconds')}),flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--payload',required=True)
    parser.add_argument('--input-root',default='/kaggle/input');parser.add_argument('--output-root',default='/kaggle/working')
    parser.add_argument('--max-seconds',type=float,default=1800.)
    main(parser.parse_args())

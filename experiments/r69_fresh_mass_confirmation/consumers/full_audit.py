"""Freeze R69 research-only paired outputs before any answer-ledger evaluation."""
import hashlib,json,os
from pathlib import Path
from functools import lru_cache
import pandas as pd
from component_mask import RetrievalMask
from metric_key import metric_key

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,value):Path(p).write_text(json.dumps(value,indent=2,allow_nan=False))

@lru_cache(maxsize=100000)
def key(smiles):
    k=metric_key(str(smiles));assert k,'Invalid accepted structure';return k

def audit_engine2_reuse(root,payload,pins,preflight,actual_cells):
    """Check inherited computation separately from the loader actually executed."""
    from engine2_resume import validate_cache, FREEZE_SHA256, CACHE_FILES
    from engine2_mask import audit_engine2_coverage
    root,payload=Path(root),Path(payload)
    cached=validate_cache(payload);freeze=cached['freeze'];origin=cached['origin']
    reuse=read(root/'r68_engine2_reuse.json')
    assert reuse['status']=='PASS_EXPLICIT_ENGINE2_REUSE'
    assert reuse['arm']==os.environ['R68_ARM']
    assert reuse['computation_executed_this_run'] is False and reuse['loader_executed_this_run'] is True
    assert preflight['engine2_execution_mode']==reuse['execution_mode']=='REUSED_SEALED_R69_SINGLE_ORIGIN'
    assert preflight['engine2_reuse']['computation_executed_this_run'] is False
    expected=dict(cache_freeze_sha256=FREEZE_SHA256,cache_sha256=freeze['shared_cache_sha256'],
        original_cell32_sha256=cached['original_cell_sha256'],
        cached_computation_cell32_sha256=cached['computation_cell_sha256'],
        actual_loader_sha256=cached['loader_sha256'],
        computation_payload_manifest_sha256=freeze['payload_manifest_sha256'],
        origin_notebook=origin['origin'],origin_version=origin['version'])
    for name,value in expected.items():
        assert reuse[name]==preflight['engine2_reuse'][name]==value,('Engine2 provenance differs',name)
    assert actual_cells[32]['executed_sha256']==cached['loader_sha256']
    assert actual_cells[32]['original_sha256']==cached['original_cell_sha256']
    assert cached['loader_sha256']!=cached['computation_cell_sha256']
    assert 'origin_arm' not in reuse and 'both_original_arms_byte_identical' not in reuse
    assert reuse['single_computation'] is True and reuse['cross_run_equality_tested'] is False
    assert reuse['same_fixed_origin'] is True
    assert preflight['engine2_reuse']['single_computation'] is True
    assert preflight['engine2_reuse']['cross_run_equality_tested'] is False
    assert reuse['producer_public_ranker_refit_executed'] is True
    assert reuse['original_public_ranker_refit_executed_this_run'] is False
    assert reuse['research_only'] is True and reuse['submission_eligibility_claimed'] is False
    assert reuse['upstream_training_generation_provenance_resolved'] is False
    assert reuse['selection_by_outcome'] is False and reuse['metadata_and_order_preserved'] is True
    assert reuse['current_payload_manifest_sha256']==sha(payload/'launch_manifest.json')
    for name in ('query_sha256','sample_sha256','mask_sha256','lookup_sha256','source_sha256'):
        assert reuse[name]==freeze[name],name
    assert pins['source_sha256']==freeze['source_sha256']
    assert sha(root/'eng_lists.json')==freeze['shared_cache_sha256']
    assert read(root/'eng_lists.json')==cached['lists']
    assert reuse['copied_original_receipt_sha256']==sha(root/'r68_engine2_mask.json')==origin['files']['r68_engine2_mask.json']
    assert sha(payload/CACHE_FILES['r68_engine2_mask.json'])==sha(root/'r68_engine2_mask.json')
    # Every inherited artifact is exported under an explicit provenance folder;
    # these are the producer's bytes, not newly executed computation receipts.
    for original_name,payload_name in CACHE_FILES.items():
        assert sha(root/'engine2_reused'/original_name)==sha(payload/payload_name),original_name
    assert sha(root/'engine2_reused/engine2_cache_freeze.json')==FREEZE_SHA256
    assert reuse['copied_origin_artifact_count']==len(CACHE_FILES)
    assert reuse['copied_cache_freeze_sha256']==FREEZE_SHA256
    sample=pd.read_csv(payload/'sample.csv',usecols=['molecule_id'],dtype=str)
    coverage=audit_engine2_coverage(dict(te=sample,ENG=cached['lists']),root/'r68_engine2_mask.json')
    assert reuse['coverage']==coverage and reuse['queries']==40
    assert coverage['queries_with_candidates']==40 and coverage['audited_empty_queries']==[]
    assert set(cached['lists'])==set(sample.molecule_id),'Original cell50 requires all40'
    assert reuse['candidate_count']==origin['candidates_in_export']==sum(len(x['smiles']) for x in cached['lists'].values())==1387
    assert reuse['remaining_forbidden']==0
    assert reuse['labels_loaded'] is False and reuse['query_to_identity_mapping_loaded'] is False
    assert reuse['training'] is False and reuse['gpu_used'] is False
    return reuse

def finish(root,payload,pins,integrity):
    root,payload=Path(root),Path(payload);arm=os.environ['R68_ARM']
    assert integrity['status']=='PASS_TECHNICAL_ONLY'
    assert arm in ('baseline_observer','mass_delta_only')
    preflight=read(root/'r68_source_preflight.json')
    assert preflight['status']=='PASS_REAL_EMBEDDED_SOURCE_PREFLIGHT'
    assert preflight['source_sha256']==pins['source_sha256']
    actual_cells={r['cell']:r for r in read(root/'r68_executed_frozen_cells.json')}
    for entry in preflight['cells']:
        assert actual_cells[entry['cell']]==entry, 'Runtime source differs from preflight'
    assert set(r['cell'] for r in preflight['cells'])=={32,34,48,50}
    assert actual_cells[50]['original_sha256']==actual_cells[50]['executed_sha256']
    assert preflight['cell50_policy']=='ORIGINAL_SOURCE_UNCHANGED_ALL40_NONEMPTY_SEALED'
    assert preflight['research_only'] is True and preflight['submission_eligibility_established'] is False
    reuse=audit_engine2_reuse(root,payload,pins,preflight,actual_cells)
    traces=[json.loads(s) for s in (root/'r68_engine1_trace.jsonl').read_text().splitlines()]
    assert len(traces)==40 and len({r['query_id'] for r in traces})==40
    trace={r['query_id']:r for r in traces}
    sample=pd.read_csv(payload/'sample.csv',dtype=str,keep_default_na=False)
    final=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    assert final.molecule_id.tolist()==sample.molecule_id.tolist() and len(final)==40
    assert set(trace)==set(sample.molecule_id),'Trace IDs differ from R69 sample'
    mask=RetrievalMask(payload)
    main=read(root/'r68_main_mask.json');engine2=read(root/'r68_engine2_mask.json')
    assert main['status']=='PASS_ENGINE1_ONLY'
    assert engine2['status']=='PASS_ENGINE2_RETRIEVAL_MASK'
    assert (root/'r68_pubchem_source_patch.json').is_file()
    from pubchem_mask import SOURCE_PINS
    pcpatch=read(root/'r68_pubchem_source_patch.json')
    assert pcpatch['source_sha256']==SOURCE_PINS
    assert pcpatch['patched_worker_sha256']==sha(root/'probe_core2.py')
    assert pcpatch['patched_runner_sha256']==sha(root/'pc_runner.py')
    assert pcpatch['workers']==1 and pcpatch['failure_policy']=='fail_fast'
    pcfiles=sorted(root.glob('r68_pubchem_mask_*.jsonl'))
    pcrows=[json.loads(line) for p in pcfiles for line in p.read_text().splitlines() if line.strip()]
    assert pcrows,'Missing PubChem runtime mask receipts'
    for r in pcrows:
        assert r['remaining_forbidden']==0 and r['rows_before']==r['removed']+r['rows_after']
        assert r['protocol']=='R68_RETRIEVAL_MASK_V1' and r['query_mapping_loaded'] is False
        assert r['mask_sha256']==sha(payload/'reference_mask.json')
        assert r['lookup_sha256']==sha(payload/'reference_identity_lookup.parquet')
    pcstages={r['stage'] for r in pcrows}
    assert sum(r['stage']=='pubchem_before_pass1' for r in pcrows)==40
    assert 'pubchem_best_pool_fz_before_max' in pcstages
    assert sum(r['stage']=='pubchem_best_pool_fz_before_max' for r in pcrows)>=40
    assert sum(r['stage']=='pubchem_best_pool_fz_before_max' and float(r['ppm'])==10. for r in pcrows)==40
    stages={}
    for path in sorted(root.glob('submission*.csv')):
        df=pd.read_csv(path,dtype=str,keep_default_na=False)
        if list(df.columns)!=['molecule_id','smiles'] or not df.molecule_id.is_unique:continue
        if set(df.molecule_id)!=set(sample.molecule_id):continue
        stages[path.name]={str(m):[key(s) for s in v.split(';') if s] for m,v in df.itertuples(index=False)}
    outside=pd.read_parquet(root/'outsider_evidence.parquet')
    outside_blocked_generated=0
    for r in outside.itertuples(index=False):
        if mask.forbidden(str(r.smiles)):
            assert r.source in ('main_tail','fusion_overflow'),'Forbidden recovered outsider'
            assert key(r.smiles) in {key(g['smiles']) for g in trace[str(r.molecule_id)]['generated_proposals']}
            outside_blocked_generated+=1
    outputs=[];prior_path=next(Path('/kaggle/input').rglob('pool_popularity.csv'))
    assert sha(prior_path)==pins['prior_full_sha256']
    prior_keys=set(pd.read_csv(prior_path,usecols=['inchikey14'],dtype=str).inchikey14.dropna())
    metadata_hits=0;forbidden_generated_final=0
    for mid,answer in final.itertuples(index=False):
        t=trace[mid];assert t['arm']==arm and t['generation_audit']['audit_complete']
        generated=[]
        for item in t['generated_proposals']:
            g=dict(item);k=key(g['smiles']);g['metric_key']=k
            g['rank_by_stage']={name:(values[mid].index(k)+1 if k in values[mid] else 0) for name,values in stages.items()}
            g['known_documentation_prior_entry']=bool(k in prior_keys or g['key'] in prior_keys)
            metadata_hits+=int(g['known_documentation_prior_entry']);generated.append(g)
        genkeys={g['metric_key'] for g in generated}
        values=answer.split(';');keys=[key(s) for s in values]
        assert 1<=len(values)<=25 and len(set(keys))==len(keys)
        records=[]
        for rank,(smiles,k) in enumerate(zip(values,keys),1):
            forbidden=mask.forbidden(smiles)
            assert not forbidden or k in genkeys,'Forbidden final without legitimate same-query generation'
            forbidden_generated_final+=int(forbidden)
            records.append(dict(smiles=smiles,key=k,rank=rank,generated_in_engine1=k in genkeys))
        outputs.append(dict(query_id=mid,arm=arm,final_top25=records,generated_proposals=generated,
            recovered_candidates=t['recovered_candidates'],generation_audit=t['generation_audit']))
    (root/'r68_predictions.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in outputs))
    dreams=[r for r in pcrows if r['stage']=='dreams_mass_fill_before_selection']
    candidate_audit=pd.read_csv(root/'candidate_audit.csv')
    if not dreams:assert int(candidate_audit.dreams_added.sum())==0
    channels={k:main[k] for k in ('main_library','external_library','main_pool','analog_seeds')}
    channels.update(engine2=dict(engine2,execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN',
        computation_executed_this_run=False,reuse_receipt=reuse),pubchem=dict(status='PASS',records=pcrows,remaining_forbidden=0),
      dreams=dict(status='PASS' if dreams else 'ORIGINAL_GATE_NOT_INVOKED',records=dreams,
                  added=int(candidate_audit.dreams_added.sum()),remaining_forbidden=0),
      outsiders=dict(status='PASS',rows=len(outside),legitimate_generated_forbidden=outside_blocked_generated,
                     remaining_forbidden_retrieved=0,source='only already audited engine/fusion/main/PubChem lists'))
    executed=dict(arm=arm,payload_manifest_sha256=sha(payload/'launch_manifest.json'),
      payload_source_sha256={p.name:sha(p) for p in payload.glob('*.py')},
      frozen_runner_adaptations=integrity['source_adaptations'])
    save(root/'r68_executed_sources.json',executed)
    report=dict(status='PASS_FULL0480_MASKED_INTEGRATION',scope='R69_FRESH40_FULL0480_RETRIEVAL_WITHDRAWAL_CONFIRMATION_RESEARCH',arm=arm,n_queries=40,n_spectra=137,channels=channels,
      full_integrity=integrity,mask_sha256=sha(payload/'reference_mask.json'),lookup_sha256=sha(payload/'reference_identity_lookup.parquet'),
      prior_sha256=sha(prior_path),prior_weights_unchanged=True,weights_unchanged=True,
      runtime_source_sha256=executed['payload_source_sha256'],payload_manifest_sha256=executed['payload_manifest_sha256'],
      new_experimental_training=False,original_public_ranker_refit_preserved=True,
      original_public_ranker_refit_executed_this_run=False,
      engine2_execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN',engine2_cache_sha256=reuse['cache_sha256'],
      engine2_reuse=reuse,
      engine1_weights=read(payload/'engine1_weight_pins.json'),
      final_forbidden_allowed_only_with_generated_lineage=forbidden_generated_final,
      generated_candidates_with_existing_prior_metadata=metadata_hits,
      metadata_exposure_retained=True,unseen_class3_generalization_claimed=False,
      research_only=True,submission_eligibility_established=False,
      upstream_ranker_generation_provenance_fully_resolved=False,
      source_sha256=pins['source_sha256'],query_sha256=sha(payload/'queries.parquet'),sample_sha256=sha(payload/'sample.csv'),answers_loaded=False,submission=False)
    save(root/'r68_runtime_audit.json',report)
    names=['r68_predictions.jsonl','r68_runtime_audit.json','r68_engine1_trace.jsonl','r68_main_mask.json',
           'r68_engine2_mask.json','r68_engine2_reuse.json','eng_lists.json','r68_pubchem_source_patch.json','r68_backfill_source_patch.json','r68_frozen_recovery_check.json',
           'r68_legacy_integrity.json','r68_executed_sources.json','r68_executed_frozen_cells.json','r68_source_preflight.json','submission.csv','neural_candidate_features.parquet',
           'frozen_candidate_evidence.parquet','outsider_evidence.parquet','v43_execution_receipt.json']
    from engine2_resume import CACHE_FILES
    names += [p.name for p in pcfiles]+['candidate_audit.csv']+list(stages)
    names += ['engine2_reused/'+name for name in CACHE_FILES]
    names += ['engine2_reused/engine2_cache_freeze.json']
    names=list(dict.fromkeys(names))
    save(root/'r68_complete.json',dict(status='COMPLETE_FULL0480_MASKED_ARM',arm=arm,queries=40,n_spectra=137,
      files={n:sha(root/n) for n in names},labels_loaded=False,training=False,submission=False,
      engine2_execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN',engine2_cache_sha256=reuse['cache_sha256'],
      engine2_computation_executed_this_run=False,
      research_only=True,submission_eligibility_established=False,
      upstream_ranker_generation_provenance_fully_resolved=False,
      source_sha256=pins['source_sha256'],scope='R69_FRESH40_FULL0480_RETRIEVAL_WITHDRAWAL_CONFIRMATION_RESEARCH'))

"""Complete pinned0.480; benchmark paths, reference masking and diagnostic exports."""
import os,json,hashlib,shutil,sys,time
from pathlib import Path
SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
SECOND_SHA='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def patched_runner(original):
    needle="        exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)"
    replacement="""        code=''.join(c['source'])
        if i==32:
            from mask_references import patch_engine_cell
            code=patch_engine_cell(code)
        if i==28:
            old=\"assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\"
            assert code.count(old)==1
            code=code.replace(old,\"assert comp == os.path.realpath(os.environ['R61_COMP'])\")
        exec(compile(code,f'pipeline_cell_{i}','exec'),scope)
        if i==26:scope['COMP']=os.environ['R61_COMP']
        if i==36:
            from mask_references import mask_main_caches
            mask_main_caches(scope)
        if i==37:
            assert scope['_EXTERNAL_REFERENCE_STATE']['path'] is not None and not scope['_EXTERNAL_REFERENCE_STATE']['error'], 'Masked reference stage failed'
"""
    assert original.count(needle)==1
    result=original.replace(needle,replacement.rstrip())
    needle='    export(scope,root)'
    replacement="""    export(scope,root)
    pools={}
    for mid in sorted(scope['te'].molecule_id.astype(str).unique()):
        values=list(scope['BASE'].get(mid,([],[],0.))[0])
        values+=list(scope.get('PREFUSION_LISTS',{}).get(mid,[]))
        values+=list(scope.get('ENG',{}).get(mid,{}).get('smiles',[]))
        values+=list(scope.get('PC',{}).get(mid,{}).get('pc',[]))
        pools[mid]=list(dict.fromkeys(values))[:500]
    (root/'r61_candidate_context.json').write_text(json.dumps(pools))
"""
    assert result.count(needle)==1;result=result.replace(needle,replacement.rstrip())
    result=result.replace('source_adaptations=[]',"source_adaptations=['R61 query paths','R61 identity-group references excluded; catalogues preserved','diagnostic candidate export','CPU thread limit1']")
    compile(result,'r61_patched_runner','exec');return result

def main():
    payload=Path(sys.argv[1]).resolve();root=Path('/kaggle/working');os.chdir(root)
    pins=json.loads((payload/'launch_manifest.json').read_text())
    for name,h in pins['files'].items():assert sha(payload/name)==h,name
    model_hits=[p for p in Path('/kaggle/input').rglob('final_model.pt') if (p.parent/'config_used.json').exists() and sha(p)==SECOND_SHA]
    assert len(model_hits)==1,'Missing pinned second model; stop before full pipeline'
    prior_paths=list(Path('/kaggle/input').rglob('pool_popularity.csv'))
    assert len(prior_paths)==1 and sha(prior_paths[0])==pins['prior_full_sha256'], 'Pinned documentation prior changed'
    source=payload/'public_0480.ipynb';assert sha(source)==SOURCE_SHA
    comp=root/'r61_comp';comp.mkdir(exist_ok=False)
    train=next(p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda' in str(p))
    (comp/'train.parquet').symlink_to(train)
    shutil.copyfile(payload/'queries.parquet',comp/'test.parquet');shutil.copyfile(payload/'sample.csv',comp/'sample_submission.csv')
    os.environ.update(R61_COMP=str(comp),R61_PAYLOAD=str(payload),R61_AUDIT_DIR=str(root),
        CASMI_TEST_PATH=str(comp/'test.parquet'),CASMI_SAMPLE_PATH=str(comp/'sample_submission.csv'))
    scope={'__name__':'r61_full_base'};adaptations=[]
    nb=json.loads(source.read_text(encoding='utf-8'))
    for i,c in enumerate(nb['cells']):
        if c['cell_type']!='code' or i in (7,8,20):continue
        code=''.join(c['source'])
        if i==5:
            needle="assert COMP is not None, 'Attach the competition data (enveda-CASMI26-molecule-id-mass-spectra)'"
            assert code.count(needle)==1;code=code.replace(needle,needle+"\nCOMP=Path(os.environ['R61_COMP'])")
            adaptations.append(dict(cell=i,change='benchmark query/sample paths'))
        print('R61 OUTER CELL',i,'START',flush=True)
        exec(compile(code,f'public_0480_cell_{i}','exec'),scope)
        if i==5:
            scope['display']=lambda *a,**k:None;scope['tiles']=lambda *a,**k:None
            scope['note']=lambda *a,**k:None
            assert scope['IS_RERUN'] and scope['RUN_PIPELINE'],'Refuse fast sample/placeholder mode'
        if i==11:
            before=scope['MODULES']['runner.py'];after=patched_runner(before)
            scope['MODULES']['runner.py']=after;scope['MODULE_SHA256']['runner.py']=hashlib.sha256(after.encode()).hexdigest()
            adaptations.append(dict(cell=i,change='benchmark routing, group mask and candidate export',
                original_sha256=hashlib.sha256(before.encode()).hexdigest(),adapted_sha256=hashlib.sha256(after.encode()).hexdigest()))
        if i==12:
            original_materialise=scope['materialise_sources']
            def checked_materialise():
                bundle=original_materialise()
                for name,digest in scope['MODEL_PINS'].items():
                    assert sha(Path(bundle)/name)==digest, 'Public bundle mismatch:'+name
                scope['R61_PUBLIC_PIN_CHECKED']=True
                return bundle
            scope['materialise_sources']=checked_materialise
        print('R61 OUTER CELL',i,'DONE',flush=True)
    assert all(scope.get(k) for k in ('IS_RERUN','PIPELINE_DONE','NEURAL_OK','CONSENSUS_OK','OUTSIDERS_OK'))
    assert scope['R61_PUBLIC_PIN_CHECKED']
    assert sha(root/'ours_bundle/final_model.pt')==SECOND_SHA
    assert (root/'neural_public.parquet').exists() and (root/'neural_ours.parquet').exists()
    import pandas as pd,numpy as np
    from metric_key import metric_key
    sample=pd.read_csv(payload/'sample.csv',dtype=str,keep_default_na=False)
    final=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    assert list(final.columns)==['molecule_id','smiles'] and final.molecule_id.tolist()==sample.molecule_id.tolist()
    assert len(final)==pins['n_queries'] and final.molecule_id.is_unique
    counts=[]
    for mid,s in final.itertuples(index=False):
        values=s.split(';');assert 1<=len(values)<=25 and all(values),mid
        keys=[metric_key(x) for x in values];assert all(keys) and len(keys)==len(set(keys)),mid
        counts.append(len(values))
    shutil.copyfile(root/'submission.csv',root/'r61_baseline_0480_masked.csv')
    receipt=json.loads((root/'v43_execution_receipt.json').read_text());faults=[]
    if receipt['placeholder_rows'] or receipt['main_errors']:faults.append('placeholder_or_engine_error')
    allowed=('smiles rejected (inchi round trip):','smiles rejected (element outside VALID_ATOM_NUM):','smiles rejected (elements ')
    rejects={}
    for name,item in receipt['stages'].items():
        if item.get('status')!='ok' or item.get('error') or item.get('n_pred_fail',0) or item.get('n_feat_fail',0) or item.get('returncode',0) not in (0,None):faults.append('runtime:'+name)
        unexpected=[e for e in item.get('errors',[]) if not str(e).startswith(allowed)]
        if unexpected:faults.append('unexpected_diagnostic:'+name)
        rejects[name]=dict(messages=item.get('errors',[]),n_bad_smiles=item.get('n_bad_smiles',0),
                           scored_queries=item.get('n_mols_scored'),candidate_rows=item.get('n_cands'),scored_candidates=item.get('n_scored'))
    for name in ('ice','gl'):assert name in receipt['stages'],'Missing simulator '+name
    physical=scope['PARALLAX_DIAGNOSTICS'];merge=scope['MERGE_REPORT']
    if physical.get('error') or physical.get('time_budget_exceeded') or 'skipped' in str(physical.get('status','')):faults.append('fragment_check_incomplete')
    if merge.get('status')!='applied':faults.append('final_merge_missing')
    reference={name:json.loads((root/('r61_reference_'+name+'.json')).read_text()) for name in ('main','engine2')}
    assert all(v['status']=='PASS' and v['identities_removed']==312 and v['remaining_forbidden']==0 for v in reference.values())
    f=pd.read_parquet(root/'neural_candidate_features.parquet')
    assert f.neural_ok.all() and np.isfinite(f.neural_score).all()
    query_max=f.groupby('molecule_id').library_max.max()
    report=dict(status='PASS_TECHNICAL_ONLY' if not faults else 'FAILED_RUNTIME_INTEGRITY',faults=faults,
        source_sha256=SOURCE_SHA,source_adaptations=adaptations,queries=len(final),candidate_counts=counts,
        reference_exclusion=reference,simulator_coverage=rejects,physical=physical,merge=merge,
        public_model_pins_verified=True,two_scorers_applied=True,second_scorer_sha256=SECOND_SHA,
        library_similarity_ge087=int((query_max>=.87).sum()),high_similarity_is_not_automatically_alias=True,
        outcome_metrics_computed=False,public_final_weights_exposed=True,sealed_reserves_opened=False,
        submission_requested=False,baseline_sha256=sha(root/'r61_baseline_0480_masked.csv'))
    (root/'r61_runtime_integrity.json').write_text(json.dumps(report,indent=2,default=str))
    assert not faults,faults
    print('R61 FULL BASE TECHNICAL PASS',json.dumps({k:report[k] for k in ('status','queries','two_scorers_applied','library_similarity_ge087')}),flush=True)
if __name__=='__main__':main()

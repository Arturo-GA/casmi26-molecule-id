"""Pinned MIDX continuation: exact channel caches and explicit zero-candidate abstention; no answer access."""
import hashlib,json,os,shutil,sys,time
from pathlib import Path
from recovery import benign_rejection

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def patched_runner(original):
    needle="        exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)"
    replacement="""        code=''.join(c['source'])
        if i==28:
            old=\"assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\"
            assert code.count(old)==1
            code=code.replace(old, \"assert comp == os.path.realpath(os.environ['R10_COMP'])\")
        from recovery import patch_cell
        code=patch_cell(i,code,scope)
        exec(compile(code,f'pipeline_cell_{i}','exec'),scope)
        if i==26:
            scope['COMP']=os.environ['R10_COMP']
"""
    assert original.count(needle)==1
    result=original.replace(needle,replacement.rstrip())
    needle="    export(scope,root)"
    replacement="""    export(scope,root)
    pools={}
    for mid in sorted(scope['te'].molecule_id.astype(str).unique()):
        values=list(scope['BASE'].get(mid,([],[],0.))[0])
        values+=list(scope.get('PREFUSION_LISTS',{}).get(mid,[]))
        values+=list(scope.get('ENG',{}).get(mid,{}).get('smiles',[]))
        values+=list(scope.get('PC',{}).get(mid,{}).get('pc',[]))
        pools[mid]=list(dict.fromkeys(values))[:500]
    (root/'r10_candidate_context.json').write_text(json.dumps(pools))
"""
    assert result.count(needle)==1
    result=result.replace(needle,replacement.rstrip()).replace("source_adaptations=[]", "source_adaptations=['R10 query/sample paths','allow exact benchmark path in preflight','export label-free candidate context','R21 exact channel-cache reuse','R21 documented zero-candidate abstention']")
    compile(result,'patched_runner.py','exec')
    return result

def main():
    payload=Path(sys.argv[1]).resolve();root=Path('/kaggle/working');os.chdir(root)
    pins=json.loads((payload/'launch_manifest.json').read_text())
    original=payload/'public_0479.ipynb';assert sha(original)==pins['files']['public_0479.ipynb']
    comp=root/'r10_comp';comp.mkdir(exist_ok=True)
    train=next(p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda' in str(p))
    if not (comp/'train.parquet').exists():(comp/'train.parquet').symlink_to(train)
    shutil.copyfile(payload/'queries.parquet',comp/'test.parquet');shutil.copyfile(payload/'sample.csv',comp/'sample_submission.csv')
    os.environ.update(R10_COMP=str(comp),CASMI_TEST_PATH=str(comp/'test.parquet'),CASMI_SAMPLE_PATH=str(comp/'sample_submission.csv'))
    scope={'__name__':'r10_public_baseline'};notebook=json.loads(original.read_text(encoding='utf-8'));adaptations=[]
    for i,c in enumerate(notebook['cells']):
        if c['cell_type']!='code':continue
        if i in (6,7,19):continue # charts only, no prediction mutations
        s=''.join(c['source'])
        if i==4:
            needle="assert COMP is not None, 'Attach the competition data (enveda-CASMI26-molecule-id-mass-spectra)'"
            assert s.count(needle)==1
            s=s.replace(needle,needle+"\nCOMP=Path(os.environ['R10_COMP'])")
            adaptations.append(dict(cell=i,change='query/sample paths only'))
        print('R10 PUBLIC CELL',i,'START',flush=True)
        exec(compile(s,f'public_0479_cell_{i}','exec'),scope)
        if i==10:
            prior=scope['MODULES']['runner.py'];modified=patched_runner(prior)
            scope['MODULES']['runner.py']=modified;scope['MODULE_SHA256']['runner.py']=hashlib.sha256(modified.encode()).hexdigest()
            adaptations.append(dict(cell=i,change='runner query override, strict benchmark path assertion, diagnostic export, R21 exact channel-cache reuse and documented zero-candidate abstention',old_sha256=hashlib.sha256(prior.encode()).hexdigest(),new_sha256=scope['MODULE_SHA256']['runner.py']))
        if i==4:
            scope['display']=lambda *a,**k:None
            scope['tiles']=lambda *a,**k:None
            scope['note']=lambda title,text,*a,**k:print(title,text,flush=True)
        print('R10 PUBLIC CELL',i,'DONE',flush=True)
    assert scope['IS_RERUN'] and scope['PIPELINE_DONE'] and scope['NEURAL_OK'] and scope['CONSENSUS_OK']
    import pandas as pd
    final=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    query=pd.read_parquet(payload/'queries.parquet',columns=['molecule_id'])
    assert set(final.molecule_id)==set(query.molecule_id) and final.molecule_id.is_unique
    shutil.copyfile(root/'submission.csv',root/'r10_baseline_0479.csv')
    receipt=json.loads((root/'v43_execution_receipt.json').read_text())
    integrity=dict(adaptations=adaptations,source_sha256=sha(original),frozen_source_sha256=scope['FROZEN_SHA256'],
        queries=len(final),placeholder_rows=receipt['placeholder_rows'],main_errors=receipt['main_errors'],
        outsiders_ok=bool(scope['OUTSIDERS_OK']),physical=scope['PARALLAX_DIAGNOSTICS'],merge=scope['MERGE_REPORT'],
        stages=receipt['stages'],elapsed_seconds=time.time()-scope['NB_T0'],baseline_sha256=sha(root/'r10_baseline_0479.csv'))
    faults=[]
    if receipt['placeholder_rows'] or receipt['main_errors']:faults.append('missing_predictions_or_engine_error')
    if not scope['OUTSIDERS_OK']:faults.append('outside_candidate_stage_unavailable')
    if scope['MERGE_REPORT'].get('status')!='applied':faults.append('final_merge_not_applied')
    physical=scope['PARALLAX_DIAGNOSTICS']
    if physical.get('error') or physical.get('time_budget_exceeded') or 'skipped' in str(physical.get('status','')):faults.append('physical_overlay_incomplete')
    for stage in receipt['stages']:
        # Full stage objects retained for audit; failures must not silently become a confirmation.
        item=receipt['stages'][stage] if isinstance(receipt['stages'],dict) else stage
        if isinstance(item,dict) and (item.get('status')!='ok' or item.get('error') or any(not benign_rejection(e) for e in item.get('errors',[])) or item.get('n_pred_fail',0) or item.get('n_feat_fail',0) or item.get('returncode',0) not in (0,None)):faults.append('upstream_stage_failure:'+str(stage))
    integrity['nonfatal_candidate_rejections']={k:v.get('errors',[]) for k,v in integrity['stages'].items() if v.get('errors')}
    replay=json.loads((root/'recovery_replay_audit.json').read_text())
    coverage=json.loads((root/'engine2_coverage_status.json').read_text())
    if replay.get('status')!='PASS_EXACT_REPLAY' or replay.get('queries')!=480 or replay.get('changed_rankings')!=0:faults.append('recovery_replay_failed')
    postflight=json.loads((root/'recovery_postflight_replay.json').read_text())
    if postflight.get('status')!='PASS_EXACT_REPLAY' or postflight.get('queries')!=480 or postflight.get('changed_rankings')!=0:faults.append('recovery_postflight_replay_failed')
    integrity['recovery_postflight_replay']=postflight
    integrity['recovery_replay']=replay
    integrity['engine2_coverage']=coverage
    integrity['protocol_amendment']='R21 recovery v4: documented zero-candidate abstention, all 480 retained'
    integrity['faults']=faults;integrity['status']='PASS' if not faults else 'DEGRADED'
    (root/'r10_baseline_integrity.json').write_text(json.dumps(integrity,indent=2,default=str))
    print('R10 BASELINE COMPLETE',integrity['status'],'queries',len(final),'seconds',integrity['elapsed_seconds'],flush=True)
    # Preserve a degraded output for diagnostic pairing, but it cannot pass the final gate.

if __name__=='__main__':main()

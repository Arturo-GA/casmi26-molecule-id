"""R69 research-only plumbing; public .480 scientific cells stay frozen."""
import hashlib

def patched_runner(original):
    needle="        exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)"
    replacement="""        code=''.join(c['source'])
        if i in (6,9,12,14,16,18,20):
            continue  # display-only EDA; never load the labelled NP benchmark table
        if i==3:
            code=code.replace("set_matplotlib_formats('svg', 'png')","pass # noninteractive")
        if i==32:
            from engine2_resume import make_resume_cell32
            code=make_resume_cell32(code)
        if i==34:
            from pubchem_mask import patch_pubchem_cell
            code=patch_pubchem_cell(code)
        if i==48:
            from pubchem_mask import patch_backfill_cell
            code=patch_backfill_cell(code)
            from engine2_mask import patch_validation_cell48
            code=patch_validation_cell48(code)
        if i==28:
            old="assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
            assert code.count(old)==1
            code=code.replace(old,"assert comp == os.path.realpath(os.environ['R61_COMP'])")
        if i==37:
            assert code.count('num_threads=4')==1
            code=code.replace('num_threads=4','num_threads=1')
            old="bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)"
            assert code.count(old)==1
            code=code.replace(old,"assert len(_FULL)==1, 'No fallback permitted'\\n"+old)
        scope.setdefault('_R68_EXECUTED_CELLS',[]).append(dict(cell=i,
            original_sha256=hashlib.sha256(''.join(c['source']).encode()).hexdigest(),
            executed_sha256=hashlib.sha256(code.encode()).hexdigest()))
        (root/'r68_executed_frozen_cells.json').write_text(json.dumps(scope['_R68_EXECUTED_CELLS'],indent=2))
        exec(compile(code,f'pipeline_cell_{i}','exec'),scope)
        if i==26:scope['COMP']=os.environ['R61_COMP']
        if i==36:
            from integration import mask_main_caches
            mask_main_caches(scope)
        if i==37:
            assert scope['_EXTERNAL_REFERENCE_STATE']['path'] and not scope['_EXTERNAL_REFERENCE_STATE']['error']
            from integration import install_main
            install_main(scope)
"""
    assert original.count(needle)==1
    result=original.replace(needle,replacement.rstrip())
    needle='    export(scope,root)'
    replacement="""    export(scope,root)
    from integration import finish_frozen
    finish_frozen(scope,root)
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
    assert result.count('source_adaptations=[]')==1
    result=result.replace('source_adaptations=[]',"source_adaptations=['R69 fresh40 query paths and global retrieval masks','one generation rule mass correction in experimental arm only','Engine2 explicitly reused from one sealed R69 producer; not recomputed','cell50 unchanged because sealed Engine2 covers all40 nonempty queries','private research comparison; submission eligibility not established','display-only EDA skipped','CPU1','lineage export']")
    compile(result,'r69_patched_runner','exec')
    return result

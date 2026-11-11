"""R69 research comparison: frozen generation repair, fresh40 and one E2 origin."""
import hashlib,json,os
from pathlib import Path
import numpy as np
from component_mask import RetrievalMask
from generation_patch import GenerationPatch

_mask=None
def get_mask():
    global _mask
    if _mask is None:_mask=RetrievalMask(os.environ['R68_PAYLOAD'])
    return _mask

def mask_main_caches(scope):get_mask().mask_caches(scope)

def install_main(scope):
    import hooks_v1
    mask=get_mask();mask.install_pool(scope)
    E,V=scope['E'],scope['V'];mode=os.environ['R68_ARM']
    assert mode in ('baseline_observer','mass_delta_only')
    patch=GenerationPatch(E,hooks_v1,mode);patch.__enter__()
    scope['R68_GENERATION_PATCH']=patch
    original=V.run
    tracepath=Path('/kaggle/working/r68_engine1_trace.jsonl')
    assert not tracepath.exists()
    def observed(spectra,target,*args,**kwargs):
        mid=str(scope['mid']);patch.query_id=mid
        result=original(spectra,target,*args,**kwargs)
        C,X,F,names,info=result
        mask.audit_run(E,C,mid,mode)
        audit=patch.last_audit
        if audit is None:
            assert not (E._last_gen or [])
            audit=dict(mode=mode,query_id=mid,audit_complete=True,skipped=True,
                skip_reason='Engine skipped generation',parents=[],products=[],counts={},
                observer_errors=[],generation_exception=None)
        assert audit['audit_complete'],audit['observer_errors']
        lineage={str(g['key']):g for g in (E._last_gen or [])}
        recovered=[];generated=[]
        for i in range(len(C.pid)):
            row=dict(smiles=str(C.smiles[i]),key=str(C.key[i]),pid=int(C.pid[i]),mass=float(C.mass[i]),formula=str(C.formula[i]))
            if row['pid']<0:
                g=lineage[row['key']]
                row.update(origin='generated',parent_sid=int(g['parent']),
                    parent_smiles=mask.sid_smiles[int(g['parent'])],combo=list(g['combo']),raw=str(g['raw']))
                generated.append(row)
            else:
                row['origin']='retrieved';recovered.append(row)
        record=dict(query_id=mid,arm=mode,target_mass=float(target),generated_proposals=generated,
                    recovered_candidates=recovered,generation_audit=audit,info=info)
        with tracepath.open('a',encoding='utf-8') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
        mask.save('/kaggle/working/r68_main_mask.json')
        return result
    V.run=observed

def finish_frozen(scope,root):
    root=Path(root);mask=get_mask()
    rows=[json.loads(s) for s in (root/'r68_engine1_trace.jsonl').read_text().splitlines()]
    ids=set(map(str,scope['te'].molecule_id.unique()))
    assert len(rows)==len(ids)==40 and {r['query_id'] for r in rows}==ids
    assert len(scope['te'])==137,'R69 spectrum count differs'
    # The sealed R69 producer exported all40. Keep source cell50 unchanged;
    # fail instead of fabricating Engine2 fallbacks if this contract changes.
    assert set(map(str,scope.get('ENG',{})))==ids,'R69 Engine2 all40 prerequisite'
    channel_summary={}
    from engine2_mask import audit_engine2_coverage
    channel_summary['engine2_coverage']=audit_engine2_coverage(scope)
    assert channel_summary['engine2_coverage']['status']=='PASS_ENGINE2_QUERY_COVERAGE'
    # Recheck exported retrieval lists independently of their runtime hooks.
    for name,table in [('engine2',scope.get('ENG',{})),('pubchem',scope.get('PC',{}))]:
        if name=='pubchem':assert set(map(str,table))==ids,'Incomplete recovery engine '+name
        count=0
        for mid,data in table.items():
            values=data.get('smiles',[]) if name=='engine2' else data.get('pc',[])
            assert not any(mask.forbidden(str(s)) for s in values),'Forbidden recovery in '+name
            count+=len(values)
        channel_summary[name]=dict(exported_recovered=len(table),candidate_count=count,remaining_forbidden=0)
    (root/'r68_frozen_recovery_check.json').write_text(json.dumps(channel_summary,indent=2))
    mask.save(root/'r68_main_mask.json')
    patch=scope['R68_GENERATION_PATCH'];patch.__exit__(None,None,None)

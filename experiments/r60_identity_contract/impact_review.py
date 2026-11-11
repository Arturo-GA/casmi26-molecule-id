"""Independent fixed-order replay and retrospective answer impact AFTER freeze."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

def main():
    assert not (HERE/'IMPACT_REVIEW.json').exists()
    verify();disk();started=time.monotonic();freeze=read(HERE/'CORRECTED_RANKING_FREEZE.json')
    assert freeze['labels_read'] is False and freeze['raw_scores_unchanged']
    assert sha(HERE/'corrected_panels.json')==freeze['panels_sha256']
    assert sha(HERE/'cache/raw_identity.sqlite')==freeze['cache_sha256']
    p=loadz(R58/'output/proposals.npz');scores=np.load(R58/'fine_cache/scores.npy',mmap_mode='r',allow_pickle=False)
    assert sha(R58/'fine_cache/scores.npy')==freeze['raw_score_sha256']
    support=np.load(R58/'fine_cache/supported.npy',allow_pickle=False).astype(bool)
    db=readonly_db(HERE/'cache/raw_identity.sqlite');keys=dict(db.execute('SELECT smiles,metric_key FROM identity'));db.close()
    src=readonly_db(R58/'fine_cache/structures.sqlite');lookup={};checks=0
    for qi,mid in enumerate(p['query_ids']):
        path=HERE/'corrected_ranked'/f'q{qi:04d}.json';assert sha(path)==freeze['files'][path.name]
        pred=read(path);a,b=map(int,p['offsets'][qi:qi+2]);ids=p['indices'][a:b]
        for ai,arm in enumerate(ARMS):
            sequence=sorted((int(j) for j in np.flatnonzero(support[ids])),key=lambda j:(-float(scores[a+j,ai]),int(p['source_rows'][ids[j]])))
            expected=[];seen=set();limit=100 if arm in ('fp_mass16','mass','permuted_mass16') else 25
            for j in sequence:
                idx=int(ids[j])
                if idx not in lookup:lookup[idx]=src.execute('SELECT smiles FROM structures WHERE idx=?',(idx,)).fetchone()[0]
                key=keys[lookup[idx]]
                if key in seen:continue
                seen.add(key);expected.append((idx,key,float(scores[a+j,ai])))
                if len(expected)==limit:break
            actual=[(v['candidate_index'],v['key'],v['score']) for v in pred['arms'][arm]]
            assert expected==actual,(qi,arm);checks+=1
    src.close()
    sample=sorted(keys)[::max(1,len(keys)//256)][:256]
    sample+= [v['smiles'] for v in read(HERE/'KEY_MISMATCHES.json')]
    for s in sample:assert metric_key(s)==keys[s]
    save(HERE/'REPLAY_AUDIT_BEFORE_LABELS.json',dict(utc=utc(),status='PASS',rankings_checked=checks,
        direct_metric_checks=len(sample),labels_read=False,all_source_hashes_verified=True))
    # Only now open already-observed answers, never a sealed reserve.
    label_path=R10/'upload/labels.json';base_path=ROOT/'experiments/r53_catalogue_coverage/per_query.parquet'
    save(HERE/'ANSWER_JOIN_RECEIPT.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'CORRECTED_RANKING_FREEZE.json'),
        labels_sha256=sha(label_path),baseline_sha256=sha(base_path),observed_development_only=True,sealed_reserves_opened=False))
    labels={v['molecule_id']:v for v in read(label_path)};base=pd.read_parquet(base_path)
    old_metrics=loadz(R58/'evaluation_metrics.npz');assert old_metrics['names'].tolist()==list(ARMS)
    old_per=pd.read_parquet(R58/'per_query.parquet')
    new_ranks=np.zeros((len(ARMS),512),np.int32);examples=[]
    for qi,row in enumerate(base.itertuples()):
        pred=read(HERE/'corrected_ranked'/f'q{qi:04d}.json');assert row.molecule_id==pred['molecule_id']
        truth=labels[row.molecule_id]['key'];assert truth==row.key
        for ai,arm in enumerate(ARMS):
            limit=100 if arm=='fp_mass16' else 25
            candidate_keys=[v['key'] for v in pred['arms'][arm][:limit]]
            new_ranks[ai,qi]=candidate_keys.index(truth)+1 if truth in candidate_keys else 0
        old=int(old_metrics['ranks'][0,qi]);new=int(new_ranks[0,qi])
        if old!=new or bool(old_per.iloc[qi].new_top25_outside_context):
            examples.append(dict(molecule_id=row.molecule_id,old_primary_rank=old,new_primary_rank=new,
                outside_old_context=bool(row.expanded_pool_rank==0),previous_incremental=bool(old_per.iloc[qi].new_top25_outside_context)))
    def summary(ranks):
        out={}
        for ai,arm in enumerate(ARMS):
            rr=ranks[ai];v=np.zeros(512);mask=(rr>0)&(rr<=25);v[mask]=1/rr[mask]
            out[arm]=dict(mrr25=float(v.mean()),top1_count=int((rr==1).sum()),top25_count=int(mask.sum()))
        return out
    oldsum=summary(old_metrics['ranks']);newsum=summary(new_ranks)
    outside=base.expanded_pool_rank.to_numpy()==0;newhits=(new_ranks[0]>0)&(new_ranks[0]<=25)
    preserved=sum(x['previous_incremental'] and 0<x['new_primary_rank']<=25 for x in examples)
    report=dict(status='R60_IDENTITY_CORRECTION_AUDITED',utc=utc(),seconds=time.monotonic()-started,
        input_audit=read(HERE/'R59_INPUT_AUDIT.json'),rankings_checked=checks,changed_lists=freeze['changed_lists'],
        metric_rank_changes=int((new_ranks!=old_metrics['ranks']).sum()),old_metrics=oldsum,corrected_metrics=newsum,
        previous_five_incremental_preserved=int(preserved),new_top25_outside_context=int((outside&newhits).sum()),
        affected_or_incremental_examples=examples,baseline_preserved=True,existing_scores_unchanged=True,
        results_are_retrospective=True,labels_opened_only_after_freeze=True,sealed_reserves_opened=False,
        labels_never_used_in_corrected_prediction_inputs=True,new_submission=False,
        next_action='R59B_FIXED_PUBLIC_COMPONENT_INTEGRATION_THEN_R61_FULL_BASE_BRIDGE')
    np.savez_compressed(HERE/'corrected_metrics.npz',ranks=new_ranks,names=np.asarray(ARMS,dtype=str))
    save(HERE/'IMPACT_REVIEW.json',report)
    text=('R60 completado: dos discrepancias de identidad en113217estructuras.\n'
        'Clave calculada sobre el texto de salida, con representacion separada.\n'
        f'Listas corregidas:{freeze["changed_lists"]}/5120; rangos verdaderos modificados:{report["metric_rank_changes"]}.\n'
        f'Recuperaciones adicionales anteriores conservadas:{preserved}/5.\n'
        f'R58 primario corregido:{newsum["fp_mass16"]}.\n'
        'Base publica:0 cambios de identidad,0 diferencias de features reutilizadas.\n'
        'Auditoria:5120listas reconstruidas independientemente; fuentes congeladas.\n'
        'Sin nueva evidencia de generalizacion; esto corrige un contrato operativo.\n'
        'R59 original permanece fallido e intacto. Continuar en carpeta R59B separada.\n')
    (HERE/'RESULTS.txt').write_text(text,encoding='utf-8');state('COMPLETE_AUDITED',active_process=False,scientific_status=report['status'])
    print(json.dumps({k:report[k] for k in ('status','metric_rank_changes','previous_five_incremental_preserved','new_top25_outside_context','corrected_metrics')},indent=2),flush=True)

if __name__=='__main__':main()

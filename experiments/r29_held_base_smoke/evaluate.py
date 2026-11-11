"""Audit the completed technical smoke and score the12 observed-development queries."""
import sys,collections,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
sys.path.append(str(HERE/'upload'))
from metric_key import metric_key

def metric(rows,field):
    rr=[r[field] for r in rows]
    return dict(n=len(rr),top1=sum(v==1 for v in rr),top3=sum(0<v<=3 for v in rr),recall25=sum(v>0 for v in rr),mrr25=float(np.mean([1/v if v else 0 for v in rr])))

def main():
    begin=time.monotonic();out=HERE/'output';manifest=read(HERE/'upload/launch_manifest.json')
    for name,digest in manifest['files'].items():assert sha(HERE/'upload'/name)==digest,name
    complete=read(out/'r29_complete.json');integrity=read(out/'r10_baseline_integrity.json');receipt=read(out/'r29_student_receipt.json')
    assert complete['status']=='COMPLETE_TECHNICAL_SMOKE' and complete['queries']==12
    assert integrity['status']=='PASS' and not integrity['faults'] and integrity['placeholder_rows']==integrity['main_errors']==0
    assert receipt['candidate_rows']==300 and receipt['queries']==12
    assert sha(out/'r10_baseline_0479.csv')==integrity['baseline_sha256']
    pins=read(HERE/'upload/checkpoint_pins.json');assert integrity['held_checkpoints']['best_validation_model.pt']==pins['sanpier']['best_validation_model.pt']
    assert integrity['held_checkpoints']['fpnet_fold1.pt']==pins['fold1']
    for channel in ['main','engine2']:
        ref=read(out/f'r29_reference_{channel}.json');assert ref['status']=='PASS' and ref['remaining_forbidden']==0 and ref['identities_removed']==12
    for stage in integrity['stages'].values():assert stage['status']=='ok' and not stage.get('errors') and not stage.get('n_pred_fail',0) and not stage.get('n_feat_fail',0)
    base=pd.read_csv(out/'r10_baseline_0479.csv',dtype=str,keep_default_na=False).set_index('molecule_id')
    final=pd.read_csv(out/'r29_benchmark_reranked.csv',dtype=str,keep_default_na=False).set_index('molecule_id')
    features=pd.read_parquet(out/'r29_student_scores.parquet');neural=pd.read_parquet(out/'neural_candidate_features.parquet')
    selected=read(HERE/'selection.json')['selected'];assert set(base.index)==set(final.index)=={r['query_id'] for r in selected}
    assert len(features)==300 and features.molecule_id.nunique()==12
    localpins={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ['.json','.csv','.parquet','.log']}
    save(HERE/'evaluation_freeze.json',dict(utc=utc(),code_sha256=sha(Path(__file__)),output_hashes=localpins,selection_sha256=sha(HERE/'selection.json'),
        metadata='12 development queries selected before outputs; not a blinded or powered confirmation; no parameter selection'))
    rows=[];table=[];moved=0;protected_groups=0;fusions=0;unsupported=0
    for truth in selected:
        mid=truth['query_id'];b=base.loc[mid,'smiles'].split(';');f=final.loc[mid,'smiles'].split(';')
        assert len(b)==len(f)==25 and len(set(b))==25 and sorted(b)==sorted(f)
        t=features[features.molecule_id==mid].sort_values('baseline_rank');assert t.smiles.tolist()==b and t.baseline_rank.tolist()==list(range(1,26))
        formulas=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in b];assert formulas==t.formula.tolist()
        score=t.r28_score.to_numpy(float);support=t.supported.to_numpy(bool);unsupported+=int((~support).sum());expected=list(b)
        for formula in set(formulas):
            slots=[i for i,v in enumerate(formulas) if v==formula]
            if len(slots)<2:continue
            if not all(support[i] and math.isfinite(score[i]) for i in slots):protected_groups+=1;continue
            ranked=sorted(slots,key=lambda i:(-score[i],i));rank_by_signal={i:rank for rank,i in enumerate(ranked,1)}
            joint={i:7/(3+rank)+3/(3+rank_by_signal[i]) for rank,i in enumerate(slots,1)}
            permutation=sorted(slots,key=lambda i:(-joint[i],i))
            for slot,source in zip(slots,permutation):expected[slot]=b[source]
            fusions+=1
        assert expected==f,mid
        key=metric_key(truth['smiles']);assert key==truth['key'];bk=[metric_key(s) for s in b];fk=[metric_key(s) for s in f]
        assert None not in bk and len(set(bk))==25
        rb=bk.index(key)+1 if key in bk else 0;rf=fk.index(key)+1 if key in fk else 0
        leader_changed=bk[0]!=fk[0];changed=sum(x!=y for x,y in zip(b,f));moved+=changed
        # Exploratory signal-only diagnostics do not change any shipped fusion weight.
        signal_order=sorted(range(25),key=lambda i:(-(score[i] if support[i] else -math.inf),i));sk=[bk[i] for i in signal_order]
        rs=sk.index(key)+1 if key in sk else 0
        libs=neural[neural.molecule_id==mid].library_max.unique();assert len(libs)==1
        row=dict(query_id=mid,key=key,stratum=truth['stratum'],formula=truth['formula'],baseline_rank=rb,reranked_rank=rf,signal_only_rank=rs,
            library_max=float(libs[0]),leader_changed=leader_changed,moved_candidate_positions=changed,reciprocal_rank_delta=(1/rf if rf else 0)-(1/rb if rb else 0),
            truth_in_candidates=bool(rb),truth_supported=bool(support[rb-1]) if rb else None)
        rows.append(row)
        for rank,(smiles,k) in enumerate(zip(b,bk),1):
            table.append(dict(query_id=mid,key=k,smiles=smiles,formula=formulas[rank-1],baseline_rank=rank,reranked_rank=fk.index(k)+1,
                supported=bool(support[rank-1]),score=float(score[rank-1]) if support[rank-1] else None,is_truth=k==key))
    baseline=metric(rows,'baseline_rank');reranked=metric(rows,'reranked_rank');signal=metric(rows,'signal_only_rank')
    result=dict(status='COMPLETE_TECHNICAL_SMOKE_AUDITED',utc=utc(),seconds=time.monotonic()-begin,baseline=baseline,reranked=reranked,
        delta_mrr25=reranked['mrr25']-baseline['mrr25'],top1_corrected=sum(r['baseline_rank']!=1 and r['reranked_rank']==1 for r in rows),
        top1_damaged=sum(r['baseline_rank']==1 and r['reranked_rank']!=1 for r in rows),rank_improved=sum(r['reciprocal_rank_delta']>0 for r in rows),
        rank_worsened=sum(r['reciprocal_rank_delta']<0 for r in rows),leader_changes=sum(r['leader_changed'] for r in rows),
        changed_lists=sum(r['moved_candidate_positions']>0 for r in rows),moved_candidate_positions=moved,
        high_similarity_queries=sum(r['library_max']>=.87 for r in rows),unsupported_candidates=unsupported,abstained_formula_groups=protected_groups,applied_formula_groups=fusions,
        exploratory_signal_alone=signal,strata={st:dict(baseline=metric([r for r in rows if r['stratum']==st],'baseline_rank'),reranked=metric([r for r in rows if r['stratum']==st],'reranked_rank')) for st in sorted({r['stratum'] for r in rows})},
        gpu_runtime_seconds=complete['seconds'],checkpoint_retention='partial: Sanpier validation and PubChem fold1; other components exposed or unknown',
        statistical_improvement_claim=False,confirmation_read=False,submission=False,evaluation_freeze_sha256=sha(HERE/'evaluation_freeze.json'))
    assert unsupported==receipt['unsupported_candidate_rows'] and result['changed_lists']==receipt['changed_lists']
    save(HERE/'results/evaluation.json',result);save(HERE/'results/per_query.json',rows);save(HERE/'results/candidates.json',table)
    print(json.dumps(result,indent=2),flush=True);print(json.dumps(rows,indent=2),flush=True)

if __name__=='__main__':main()
